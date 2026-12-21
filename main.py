import os
import time

import torch
import pytorch_lightning as pl
from pytorch_lightning import seed_everything
from pytorch_lightning.strategies import DDPStrategy

from tools.utils import setup_arguments, setup_seed
from tools.checkpoint_loading import load_checkpoint_payload
from tools.tokenizers import build_tokenizers
from models.arbiter import ARBITER, Stage1Alignment


os.environ['TOKENIZERS_PARALLELISM'] = 'false'
torch.set_float32_matmul_precision('medium')


def model_state_from_payload(payload):
    for key in ('state_dict', 'module'):
        if key in payload:
            payload = payload[key]
            break
    return {k.removeprefix('module.').removeprefix('model.'): v for k, v in payload.items()}


def main():
    args, logger = setup_arguments()
    setup_seed(args['seed'])
    seed_everything(args['seed'])

    checkpoint_callback = pl.callbacks.ModelCheckpoint(
        save_top_k=1, monitor=args['monitor_metric'], mode=args['monitor_mode'],
        save_last=True, dirpath=args['checkpoint_dir'], filename='best_model',
    )
    callbacks = [checkpoint_callback]
    if args['task'] == 'alignment':
        callbacks.append(pl.callbacks.EarlyStopping(
            monitor=args['monitor_metric'], patience=15, mode=args['monitor_mode']))

    encoder_tokenizer, decoder_tokenizer = build_tokenizers(args['cxr_bert_path'], args['distilgpt2_path'])
    logger.info(''.join(f'{key}:\t{value}\n' for key, value in args.items()))

    use_cuda = torch.cuda.is_available()
    if use_cuda and args['num_gpus'] > 1:
        try:
            from pytorch_lightning.strategies import DeepSpeedStrategy
            strategy = DeepSpeedStrategy(stage=2)
        except ImportError:
            strategy = DDPStrategy(find_unused_parameters=True)
    else:
        strategy = 'auto'

    trainer = pl.Trainer(
        accelerator='cuda' if use_cuda else 'cpu',
        devices=args['num_gpus'] if use_cuda else 1,
        strategy=strategy,
        precision='bf16-mixed' if use_cuda else '32-true',
        accumulate_grad_batches=2,
        callbacks=callbacks,
        check_val_every_n_epoch=1,
        deterministic=True,
        max_epochs=args['epochs'],
        logger=False,
        log_every_n_steps=min(50, args['print_step']),
    )

    model_cls = Stage1Alignment if args['task'] == 'alignment' else ARBITER
    model = model_cls(args, encoder_tokenizer, decoder_tokenizer, logger)

    if args['phase'] == 'train':
        if args['resume'] is not None:
            trainer.fit(model=model, ckpt_path=args['resume'])
            return
        if args['load'] is not None:
            payload, resolved = load_checkpoint_payload(args['load'])
            loaded = model_state_from_payload(payload)
            state = model.state_dict()
            compatible = {k: v for k, v in loaded.items() if k in state and v.shape == state[k].shape}
            state.update(compatible)
            model.load_state_dict(state)
            print(f'Loaded {len(compatible)} tensors from {resolved}; '
                  f'{len(state) - len(compatible)} tensors are newly initialized.')
        trainer.fit(model=model)
    else:
        payload, resolved = load_checkpoint_payload(args['test_ckpt_path'])
        model.load_state_dict(model_state_from_payload(payload), strict=True)
        print(f'Evaluating {resolved}')
        start = time.time()
        trainer.test(model=model)
        print(f'Inference time: {time.time() - start:.1f} s')


if __name__ == '__main__':
    main()

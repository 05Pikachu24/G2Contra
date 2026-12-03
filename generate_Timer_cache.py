import torch
import numpy as np
import pandas as pd
import os
import argparse
from torch.utils.data import DataLoader
from tqdm import tqdm
from transformers import AutoModelForCausalLM

from data_provider.data_loader_rag_timer import Dataset_Custom, Dataset_ETT_minute, Dataset_ETT_hour

INFERENCE_BATCH_SIZE = 32


def get_args():
    parser = argparse.ArgumentParser(description='Generate Timer Cache for Multivariate Data')

    parser.add_argument('--root_path', type=str, default='./data/')
    parser.add_argument('--data_path', type=str, default='electricity.csv')
    parser.add_argument('--dataset_type', type=str, default='custom', help='custom, etth, ettm')
    parser.add_argument('--seq_len', type=int, default=96)
    parser.add_argument('--pred_len', type=int, default=96)
    parser.add_argument('--target', type=str, default='OT')
    parser.add_argument('--features', type=str, default='M', help='Must be M for multivariate')
    parser.add_argument('--embed', type=str, default='timeF',
                        help='time features encoding, options:[timeF, fixed, learned]')
    parser.add_argument('--freq', type=str, default='h',
                        help='freq for time features encoding, options:[s:secondly, t:minutely, h:hourly, d:daily, b:business days, w:weekly, m:monthly], you can also use more detailed freq like 15min or 3h')

    # parser.add_argument('--sundial_path', type=str, default='sundial-base-128m')
    parser.add_argument('--Timer_path', type=str, default='timer-base-84m')
    parser.add_argument('--output_dir', type=str, default='./data/timer_cache/') # './data/sundial_cache/'
    parser.add_argument('--device', type=str, default='cuda')
    return parser.parse_args()


def generate_cache(flag, dataset, model, device, args):

    print(f"正在处理: {flag} 集, 样本数: {len(dataset)}")

    loader = DataLoader(dataset, batch_size=32, shuffle=False, num_workers=4, drop_last=False)

    all_preds = []

    model.eval()

    dtype = torch.float32  # torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16
    with torch.no_grad():
        for batch_idx, batch_data in enumerate(tqdm(loader, desc=f"Generating {flag}")):
            # seq_x [B, L, N]
            seq_x = batch_data[0].float().to(device)
            B, L, N = seq_x.shape

            means = seq_x.mean(1, keepdim=True)
            stdev = torch.sqrt(torch.var(seq_x, dim=1, keepdim=True, unbiased=False) + 1e-5)
            seq_x_revin = (seq_x - means) / stdev
            flat_input = seq_x_revin.permute(0, 2, 1).reshape(-1, L)
            total_sequences = flat_input.shape[0]  # = B * N

            # 将B*N 切分成小块推理
            batch_preds_flat = []

            for i in range(0, total_sequences, INFERENCE_BATCH_SIZE):
                # 取切片
                micro_input = flat_input[i: i + INFERENCE_BATCH_SIZE]

                with torch.autocast(device_type="cuda", dtype=dtype):
                    # Sundial 推理
                    # micro_out = model.generate(
                    #     inputs=micro_input,
                    #     max_new_tokens=args.pred_len,
                    #     num_samples=1,
                    #     revin=False
                    # )

                    micro_out = model.generate(inputs=micro_input, max_new_tokens=args.pred_len,revin=False)

                # 截取未来部分 & 转回 CPU 节省显存
                # 假设输出 shape 是 [Micro_B, 1, Total_Len] 或 [Micro_B, Total_Len]
                if len(micro_out.shape) == 3:
                    micro_out = micro_out.squeeze(1)  # -> [Micro_B, Total_Len]

                # 截取最后 pred_len
                if micro_out.shape[-1] > args.pred_len:
                    micro_pred = micro_out[:, -args.pred_len:]
                else:
                    micro_pred = micro_out

                batch_preds_flat.append(micro_pred.cpu().numpy())

            full_batch_flat = np.concatenate(batch_preds_flat, axis=0)
            full_batch_reshaped = full_batch_flat.reshape(B, N, args.pred_len)
            all_preds.append(full_batch_reshaped)

            torch.cuda.empty_cache()

    # [Total_Samples, N, P]
    final_cache = np.concatenate(all_preds, axis=0)
    print(f"-> {flag} 完成. 最终形状: {final_cache.shape}")
    return final_cache


def main():
    args = get_args()
    freq = args.freq
    timeenc = 0 if args.embed != 'timeF' else 1

    if not os.path.exists(args.output_dir):
        os.makedirs(args.output_dir)

    print(f"加载 Timer 模型: {args.Timer_path} ...")
    # Sundial
    # model = AutoModelForCausalLM.from_pretrained(
    #     args.sundial_path,
    #     trust_remote_code=True,
    #     torch_dtype=torch.float32,
    #     # device_map=args.device
    # )

    model = AutoModelForCausalLM.from_pretrained(args.Timer_path, trust_remote_code=True,torch_dtype=torch.float32,)

    print(f"正在将模型移动到 {args.device} ...")
    model = model.to(args.device)

    Dataset_Class = None
    if args.dataset_type == 'custom':
        Dataset_Class = Dataset_Custom
    elif args.dataset_type == 'etth':
        Dataset_Class = Dataset_ETT_hour  
    elif args.dataset_type == 'ettm':
        Dataset_Class = Dataset_ETT_minute  
    else:
        raise ValueError("Unknown dataset type")

    # 依次生成 Train, Val, Test
    for flag in ['train', 'val', 'test']:
        dataset = Dataset_Class(
            root_path=args.root_path,
            data_path=args.data_path,
            flag=flag,
            size=[args.seq_len, 0, args.pred_len],
            features='M',  
            target=args.target,
            timeenc=timeenc,
            freq=freq,
            use_rag=False,
            sundial_cache_path = args.output_dir
        )

        cache_data = generate_cache(flag, dataset, model, args.device, args)

        data_name = args.data_path.split('.')[0]
        save_name = f"{data_name}_{flag}_timer_cache.npy"
        save_path = os.path.join(args.output_dir, save_name)
        np.save(save_path, cache_data)
        print(f"已保存至: {save_path}\n{'-' * 50}")


if __name__ == "__main__":
    main()
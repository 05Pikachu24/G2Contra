export CUDA_VISIBLE_DEVICES=0

model_name=G2Contra

python -u run_rag.py \
  --is_training 1 \
  --root_path ./data/ \
  --data_path electricity.csv \
  --model_id ECL_96_96 \
  --model $model_name \
  --data custom \
  --features M \
  --seq_len 96 \
  --pred_len 96 \
  --enc_in 321 \
  --dec_in 321 \
  --c_out 321 \
  --des 'Exp' \
  --batch_size 32 \
  --learning_rate 0.002 \
  --d_model 96 \
  --sundial_pred_len 96 \
  --Beta 0.7 \
  --fusion_layer_num 3 \
  --adj_channel 6 \
  --dropout 0.1 \
  --inner_dropout 0 \
  --top_k 3 \
  --nodedim 10 \
  --itr 1


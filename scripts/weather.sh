export CUDA_VISIBLE_DEVICES=0

model_name=G2Contra

python -u run_rag.py \
  --is_training 1 \
  --root_path ./data/ \
  --data_path weather.csv \
  --model_id weather_96_96 \
  --model $model_name \
  --data custom \
  --features M \
  --seq_len 96 \
  --pred_len 96 \
  --enc_in 21 \
  --dec_in 21 \
  --c_out 21 \
  --des 'Exp' \
  --batch_size 32 \
  --learning_rate 0.002 \
  --d_model 96 \
  --sundial_pred_len 96 \
  --Beta 1.0 \
  --fusion_layer_num 3 \
  --adj_channel 4 \
  --dropout 0.1 \
  --inner_dropout 0.1 \
  --top_k 3 \
  --nodedim 8 \
  --itr 1


python -u run_rag.py \
  --is_training 1 \
  --root_path ./data/ \
  --data_path weather.csv \
  --model_id weather_96_192 \
  --model $model_name \
  --data custom \
  --features M \
  --seq_len 96 \
  --pred_len 192 \
  --enc_in 21 \
  --dec_in 21 \
  --c_out 21 \
  --des 'Exp' \
  --batch_size 32 \
  --learning_rate 0.002 \
  --d_model 96 \
  --sundial_pred_len 96 \
  --Beta 1.0 \
  --fusion_layer_num 3 \
  --adj_channel 4 \
  --dropout 0.1 \
  --inner_dropout 0.1 \
  --top_k 3 \
  --nodedim 8 \
  --itr 1

#
python -u run_rag.py \
  --is_training 1 \
  --root_path ./data/ \
  --data_path weather.csv \
  --model_id weather_96_336 \
  --model $model_name \
  --data custom \
  --features M \
  --seq_len 96 \
  --pred_len 336 \
  --enc_in 21 \
  --dec_in 21 \
  --c_out 21 \
  --des 'Exp' \
  --batch_size 32 \
  --learning_rate 0.002 \
  --d_model 96 \
  --sundial_pred_len 96 \
  --Beta 1.0 \
  --fusion_layer_num 3 \
  --adj_channel 4 \
  --dropout 0.1 \
  --inner_dropout 0.1 \
  --top_k 3 \
  --nodedim 8 \
  --itr 1

#
python -u run_rag.py \
  --is_training 1 \
  --root_path ./data/ \
  --data_path weather.csv \
  --model_id weather_96_720 \
  --model $model_name \
  --data custom \
  --features M \
  --seq_len 96 \
  --pred_len 720 \
  --enc_in 21 \
  --dec_in 21 \
  --c_out 21 \
  --des 'Exp' \
  --batch_size 32 \
  --learning_rate 0.002 \
  --d_model 96 \
  --sundial_pred_len 96 \
  --Beta 1.0 \
  --fusion_layer_num 3 \
  --adj_channel 4 \
  --dropout 0.1 \
  --inner_dropout 0.1 \
  --top_k 3 \
  --nodedim 8 \
  --itr 1
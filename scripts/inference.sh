timestamp=`date "+%Y%0m%0d_%T"`
model_dir="bge-m3"
data_dir="/home/namdp/intent_cls/data"
wandb_run_name="namdp_intent_cls_M9"
s="123"
lr="5e-5"

CUDA_VISIBLE_DEVICES=0 python inference.py \
        --model_dir $model_dir \
        --data_dir $data_dir\
        --model_type bge-m3 \
        --logging_steps 25 \
        --save_steps 25 \
        --wandb_run_name $wandb_run_name \
        --seed $s \
        --num_train_epochs 10 \
        --train_batch_size 175 \
        --eval_batch_size 16 \
        --learning_rate $lr \
        --early_stopping 25 \
        --pooling_type avg \
        --gradient_checkpointing \
        --tuning_metric accuracy_bm_m8 \
        --pretrained \
        --pretrained_path $model_dir
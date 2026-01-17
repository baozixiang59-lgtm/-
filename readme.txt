此项目是南京邮电大学通信与信息工程学院1225013502鲍子祥人工智能与实验课期末大作业源代码。

训练和测试指令如下：

mixste：
python main_mixste.py --batch_size 4 --frames 81 --stride 81 --model mixste.mixste --token_num 81 --layer_index 3 --checkpoint ./checkpoint/hot_mixste_training --nepoch 100

python main_mixste.py --batch_size 4 --test --frames 81 --stride 81 --model mixste.mixste --previous_dir 'checkpoint/0114_1415_02_81/' 

hot+mixste：
python main_mixste.py --batch_size 4 --frames 81 --stride 81 --model mixste.hot_mixste --token_num 81 --layer_index 3 --checkpoint ./checkpoint/hot_mixste_training --nepoch 100

python main_mixste.py --batch_size 4 --test --frames 81 --stride 81 --model mixste.hot_mixste --token_num 81 --layer_index 3 --previous_dir 'checkpoint/1226_1351_48_81/'

repose+mixste：
python main_mixste_repose.py --batch_size 4 --frames 81 --stride 81 --model mixste.mixste --token_num 81 --layer_index 3 --checkpoint ./checkpoint/hot_mixste_training --nepoch 100

python main_mixste_repose.py --batch_size 4 --test --frames 81 --stride 81 --model mixste.mixste --token_num 81 --layer_index 3 --previous_dir 
'checkpoint/0113_1434_43_81'

数据集和训练权重都在dataset和checkpoint文件夹中有说明

本项目需要：
Pytorch 1.7.1 
Python 3.9
PyTorch 1.7.1 and Torchvision 0.8.2

原项目团队表述如下：
🔥HoT🔥 is tested on Ubuntu 18 with Pytorch 1.7.1 and Python 3.9. 
- Create a conda environment: ```conda create -n hot python=3.9```
- Install PyTorch 1.7.1 and Torchvision 0.8.2 following the [official instructions](https://pytorch.org/)
- ```pip3 install -r requirements.txt```
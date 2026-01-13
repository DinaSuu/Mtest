import argparse
import csv
import os
from utils import load_config, get_log_name, set_seed, save_results, \
                  get_test_acc, print_config
from datasets import cifar_dataloader, clothing_dataloader, webvision_dataloader, food101N_dataloader, animal10N_dataloader, tiny_imagenet_dataloader
import algorithms
import numpy as np
import nni
import time
import torch
from torchsummary import summary
import torch.nn as nn


def count_parameters(model):
    """统计模型参数量（适配封装类/纯nn.Module）"""
    # 遍历模型所有属性，自动找到内部的nn.Module（适配DISC/colearning等所有封装类）
    target_model = None
    for attr_name in dir(model):
        attr_val = getattr(model, attr_name)
        if isinstance(attr_val, nn.Module):
            target_model = attr_val
            break  # 取第一个找到的nn.Module（核心模型）
    
    # 适配colearning双模型结构
    if target_model is None and hasattr(model, 'model1') and isinstance(model.model1, nn.Module):
        target_model = nn.Sequential(model.model1, model.model2)
    
    if target_model is None:
        raise TypeError(f"无法识别模型类型：{type(model)}，未找到nn.Module对象")

    total_params = sum(p.numel() for p in target_model.parameters() if p.requires_grad)
    return total_params


def get_correction_accuracy(model, trainloader, device):
    """计算校正准度：模型对训练集预测与真值的准确率"""
    model.eval()
    correct = 0
    total = 0
    with torch.no_grad():
        for data in trainloader:
            inputs, labels = data
            inputs, labels = inputs.to(device), labels.to(device)
            # 适配封装类的前向传播
            if hasattr(model, 'model') and isinstance(model.model, nn.Module):
                outputs = model.model(inputs)
            elif hasattr(model, 'model1') and isinstance(model.model1, nn.Module):
                outputs = model.model1(inputs)  # colearning取第一个模型
            elif hasattr(model, 'forward'):
                outputs = model(inputs)
            else:
                raise TypeError(f"模型{type(model)}无有效前向传播方式")
            _, predicted = torch.max(outputs.data, 1)
            total += labels.size(0)
            correct += (predicted == labels).sum().item()
    model.train()
    return 100 * correct / total


def get_selection_precision(model, trainloader, device):
    """计算筛选精度：模型筛选出的干净样本的准确率（噪声标签任务核心指标）"""
    model.eval()
    correct = 0
    total = 0
    # 不同算法可能有不同的干净样本筛选逻辑，这里提供通用实现
    if hasattr(model, 'clean_indices') and model.clean_indices is not None:
        clean_indices = model.clean_indices.cpu().numpy()
        # 空索引防护
        if len(clean_indices) == 0:
            model.train()
            return 0.0
        for batch_idx, (inputs, labels) in enumerate(trainloader):
            batch_indices = np.arange(batch_idx * trainloader.batch_size, 
                                     min((batch_idx + 1) * trainloader.batch_size, len(trainloader.dataset)))
            batch_clean_mask = np.isin(batch_indices, clean_indices)
            
            if np.sum(batch_clean_mask) == 0:
                continue
                
            inputs = inputs[batch_clean_mask].to(device)
            labels = labels[batch_clean_mask].to(device)
            
            # 适配封装类的前向传播
            if hasattr(model, 'model') and isinstance(model.model, nn.Module):
                outputs = model.model(inputs)
            elif hasattr(model, 'model1') and isinstance(model.model1, nn.Module):
                outputs = model.model1(inputs)
            elif hasattr(model, 'forward'):
                outputs = model(inputs)
            else:
                raise TypeError(f"模型{type(model)}无有效前向传播方式")
            _, predicted = torch.max(outputs.data, 1)
            total += labels.size(0)
            correct += (predicted == labels).sum().item()
    else:
        # 无明确筛选时，返回校正准度作为默认值
        return get_correction_accuracy(model, trainloader, device)
    
    precision = 100 * correct / total if total > 0 else 0.0
    model.train()
    return precision


# 安全的模型设备迁移函数
def safe_move_model(model, device):
    """
    适配所有模型结构的设备迁移：
    1. 封装类（含model属性）：迁移内部model
    2. 双模型结构（colearning）：迁移model1/model2
    3. 纯nn.Module：直接迁移
    4. 兜底：遍历所有nn.Module属性迁移
    """
    # 单模型封装类
    if hasattr(model, 'model') and isinstance(model.model, nn.Module):
        model.model = model.model.to(device)
    # 双模型封装类（colearning）
    elif hasattr(model, 'model1') and isinstance(model.model1, nn.Module):
        model.model1 = model.model1.to(device)
        if hasattr(model, 'model2') and isinstance(model.model2, nn.Module):
            model.model2 = model.model2.to(device)
    # 纯nn.Module
    elif isinstance(model, nn.Module):
        model = model.to(device)
    # 兜底逻辑：遍历所有属性迁移
    else:
        for attr in dir(model):
            attr_val = getattr(model, attr)
            if isinstance(attr_val, nn.Module):
                setattr(model, attr, attr_val.to(device))
    return model


parser = argparse.ArgumentParser()
parser.add_argument('--config',
                    '-c',
                    type=str,
                    default='./configs/colearning.py',
                    help='The path of config file.')
parser.add_argument('--model_name', type=str, default='')
parser.add_argument('--dataset', type=str, default='cifar-10')
parser.add_argument('--root', type=str, default='/root/siton-data-jiang/sj/DISC-main/data')
parser.add_argument('--save_path', type=str, default='./log/')
parser.add_argument('--gpu', type=str, default='0')
parser.add_argument('--noise_type', type=str, default='sym')
parser.add_argument('--percent', type=float, default=0.2)
parser.add_argument('--seed', type=int, default=1)
parser.add_argument('--num_classes', type=int, default=100)
parser.add_argument('--momentum', type=float, default=0.99)
args = parser.parse_args()


def main():
    tuner_params = nni.get_next_parameter()
    config = load_config(args.config, _print=False)
    config.update(tuner_params)
    config['dataset'] = args.dataset
    config['root'] = args.root
    config['gpu'] = args.gpu
    config['noise_type'] = args.noise_type
    config['percent'] = args.percent
    config['seed'] = args.seed
    config['num_classes'] = config['num_classes'] if 'num_classes' in config else args.num_classes
    config['momentum'] = args.momentum
    print_config(config)
    set_seed(config['seed'])
    
    # 自动创建日志保存文件夹（避免路径不存在报错）
    os.makedirs(args.save_path, exist_ok=True)
    
    # 设置设备
    os.environ['CUDA_VISIBLE_DEVICES'] = config['gpu']
    device = torch.device(f'cuda:{config["gpu"]}' if torch.cuda.is_available() else 'cpu')

    # 初始化模型
    if config['algorithm'] == 'DISC':
        model = algorithms.DISC(config,
                                input_channel=config['input_channel'],
                                num_classes=config['num_classes'])
        train_mode = 'train_index'
        
    elif config['algorithm'] == 'colearning':
        model = algorithms.Colearning(config,
                                      input_channel=config['input_channel'],
                                      num_classes=config['num_classes'])
        train_mode = 'train'
        
    elif config['algorithm'] == 'JointOptimization':
        model = algorithms.JointOptimization(
            config,
            input_channel=config['input_channel'],
            num_classes=config['num_classes'])
        train_mode = 'train_index'
        
    elif config['algorithm'] == 'GJS':
        model = algorithms.GJS(config,
                               input_channel=config['input_channel'],
                               num_classes=config['num_classes'])
        train_mode = 'train_index'
        
    elif config['algorithm'] == 'ELR':
        model = algorithms.ELR(config,
                               input_channel=config['input_channel'],
                               num_classes=config['num_classes'])
        train_mode = 'train_index'
        
    elif config['algorithm'] == 'PENCIL':
        model = algorithms.PENCIL(config,
                                  input_channel=config['input_channel'],
                                  num_classes=config['num_classes'])
        train_mode = 'train_index'
        
    else:
        model = algorithms.__dict__[config['algorithm']](
            config,
            input_channel=config['input_channel'],
            num_classes=config['num_classes'])
        train_mode = 'train_single'
        if config['algorithm'] == 'StandardCETest':
            train_mode = 'train_index'

    # 安全迁移模型到指定设备
    model = safe_move_model(model, device)

    # 统计模型参数量（自动适配封装类）
    model_params = count_parameters(model)
    print(f'\nModel Parameters: {model_params:,} ({model_params/1e6:.2f}M)\n')

    # 加载数据
    if 'cifar' in config['dataset']:
        dataloaders = cifar_dataloader(cifar_type=config['dataset'],
                                       root=config['root'],
                                       batch_size=config['batch_size'],
                                       num_workers=config['num_workers'],
                                       noise_type=config['noise_type'],
                                       percent=config['percent'])
        trainloader, testloader = dataloaders.run(
            mode=train_mode), dataloaders.run(mode='test')

    elif 'tiny_imagenet' in config['dataset']:
        tiny_imagenet_dataloaders = tiny_imagenet_dataloader(
            root_dir=config['root'],
            batch_size=config['batch_size'],
            num_workers=config['num_workers'],
            noise_type=config['noise_type'],
            percent=config['percent'])
        trainloader, testloader = tiny_imagenet_dataloaders.run(
            mode=train_mode), tiny_imagenet_dataloaders.run(mode='test')

    elif 'clothing' in config['dataset']:
        clothing_dataloaders = clothing_dataloader(
            root_dir=config['root'],
            batch_size=config['batch_size'],
            num_workers=config['num_workers'])
        trainloader, evalloader, testloader = clothing_dataloaders.run()

    elif 'webvision' in config['dataset']:
        webvision_dataloaders = webvision_dataloader(
            root_dir_web=config['root'],
            root_dir_imgnet=config['imgnet_root'],
            batch_size=config['batch_size'],
            num_workers=config['num_workers'])
        trainloader, evalloader, testloader = webvision_dataloaders.run()

    elif 'food101N' in config['dataset']:
        food101N_dataloaders = food101N_dataloader(
            root_dir=config['root'],
            batch_size=config['batch_size'],
            num_workers=config['num_workers'])
        trainloader, testloader = food101N_dataloaders.run(mode=train_mode)

    elif 'animal' in config['dataset']:
        animal10N_dataloaders = animal10N_dataloader(
            root_dir=config['root'],
            batch_size=config['batch_size'],
            num_workers=config['num_workers'])
        trainloader, testloader = animal10N_dataloaders.run(mode=train_mode)

    num_test_images = len(testloader.dataset)

    start_epoch = 0
    epoch = 0

    # 初始化日志文件
    log_filename = os.path.join(args.save_path, 'metrics_log.csv')
    log_fields = [
        'algorithm', 'dataset', 'noise_type', 'noise_percent', 'seed',
        'epoch', 'train_accuracy', 'test_accuracy', 'correction_accuracy',
        'selection_precision', 'epoch_time', 'total_params'
    ]
    
    # 创建日志文件（如果不存在）并写入表头
    if not os.path.exists(log_filename):
        with open(log_filename, 'w', newline='', encoding='utf-8') as f:
            writer = csv.DictWriter(f, fieldnames=log_fields)
            writer.writeheader()

    # 评估随机权重模型
    if 'webvision' in config['dataset']:
        test_acc = model.evaluate(testloader)
        print(
            'Epoch [%d/%d] Test Accuracy on the %s test images: top1: %.4f, top5: %.4f'
            % (epoch, config['epochs'], num_test_images, test_acc[0],
               test_acc[1]))
        # 记录初始轮次数据
        initial_log_data = {
            'algorithm': config['algorithm'] + args.model_name,
            'dataset': config['dataset'],
            'noise_type': config['noise_type'],
            'noise_percent': config['percent'],
            'seed': config['seed'],
            'epoch': epoch,
            'train_accuracy': 0.0,
            'test_accuracy': test_acc[0],
            'correction_accuracy': 0.0,
            'selection_precision': 0.0,
            'epoch_time': 0.0,
            'total_params': model_params
        }
    else:
        test_acc = get_test_acc(model.evaluate(testloader))
        print('Epoch [%d/%d] Test Accuracy on the %s test images: %.4f' %
              (epoch, config['epochs'], num_test_images, test_acc))
        # 记录初始轮次数据
        initial_log_data = {
            'algorithm': config['algorithm'] + args.model_name,
            'dataset': config['dataset'],
            'noise_type': config['noise_type'],
            'noise_percent': config['percent'],
            'seed': config['seed'],
            'epoch': epoch,
            'train_accuracy': 0.0,
            'test_accuracy': test_acc,
            'correction_accuracy': 0.0,
            'selection_precision': 0.0,
            'epoch_time': 0.0,
            'total_params': model_params
        }
    
    # 写入初始轮次数据
    with open(log_filename, 'a', newline='', encoding='utf-8') as f:
        writer = csv.DictWriter(f, fieldnames=log_fields)
        writer.writerow(initial_log_data)

    acc_list, acc_all_list = [], []
    best_acc, best_epoch = 0.0, 0
    
    # 记录总训练开始时间（修复时间计算错误）
    total_training_start = time.time()
    
    # 加载训练标签
    if config['algorithm'] == 'DISC' or config['algorithm'] == 'StandardCETest':
        if 'cifar' in config['dataset']:
            model.get_labels(trainloader)
        elif 'tiny_imagenet' in config['dataset']:
            model.get_labels(trainloader)
        elif 'clothing' in config['dataset']:
            model.get_clothing_labels(config['root'])
            start_epoch = 0
        elif 'webvision' in config['dataset']:
            model.get_webvision_labels(config['root'])
        elif 'food101N' in config['dataset']:
            model.get_food101N_labels(config['root'])
        elif 'animal' in config['dataset']:
            model.get_animal10N_labels(config['root'])
        model.weak_labels = model.labels.detach().clone()
        print('The labels are loaded!!!')

    # 开始训练循环
    for epoch in range(start_epoch, config['epochs']):
        # 记录每轮开始时间
        epoch_start_time = time.time()
        
        # 训练
        model.train(trainloader, epoch)
        
        # 计算每轮耗时
        epoch_time = time.time() - epoch_start_time
        
        # 计算校正准度和筛选精度
        correction_acc = get_correction_accuracy(model, trainloader, device)
        selection_precision = get_selection_precision(model, trainloader, device)
        
        # 计算训练准确率（如果模型有train_evaluate方法，否则用校正准度）
        if hasattr(model, 'train_evaluate'):
            train_acc = get_test_acc(model.train_evaluate(trainloader))
        else:
            train_acc = correction_acc

        # 评估测试集
        log_data = {
            'algorithm': config['algorithm'] + args.model_name,
            'dataset': config['dataset'],
            'noise_type': config['noise_type'],
            'noise_percent': config['percent'],
            'seed': config['seed'],
            'epoch': epoch + 1,
            'train_accuracy': train_acc,
            'correction_accuracy': correction_acc,
            'selection_precision': selection_precision,
            'epoch_time': epoch_time,
            'total_params': model_params
        }

        if 'webvision' in config['dataset']: 
            # webvision需要在验证集和测试集上评估
            val_acc = model.evaluate(evalloader)
            print(
                'Epoch [%d/%d] Val Accuracy on the %s val images: top1: %.4f top5: %.4f %%'
                % (epoch + 1, config['epochs'], num_test_images, val_acc[0],
                   val_acc[1]))

            test_acc = model.evaluate(testloader)
            if best_acc < test_acc[0]:
                best_acc, best_epoch = test_acc[0], epoch

            print(
                'Epoch [%d/%d] Test Accuracy on the %s test images: top1: %.4f, top5: %.4f. %%'
                % (epoch + 1, config['epochs'], num_test_images, test_acc[0],
                   test_acc[1]))

            log_data['test_accuracy'] = test_acc[0]
            
            if epoch >= config['epochs'] - 10:
                acc_list.extend([test_acc[0]])
            acc_all_list.extend([test_acc[0]])

        else:
            # 普通数据集评估
            test_acc = get_test_acc(model.evaluate(testloader))

            if best_acc < test_acc:
                best_acc, best_epoch = test_acc, epoch

            print(
                'Epoch [%d/%d] Test Accuracy on the %s test images: %.4f %%' %
                (epoch + 1, config['epochs'], num_test_images, test_acc))

            log_data['test_accuracy'] = test_acc
            
            if epoch >= config['epochs'] - 10:
                acc_list.extend([test_acc])

            if 'clothing' in config['dataset']:
                trainloader, evalloader, testloader = clothing_dataloaders.run()
            acc_all_list.extend([test_acc])
        
        # 写入本轮日志数据
        with open(log_filename, 'a', newline='', encoding='utf-8') as f:
            writer = csv.DictWriter(f, fieldnames=log_fields)
            writer.writerow(log_data)
        
        # 打印本轮关键指标
        print(f'Epoch [{epoch+1}/{config["epochs"]}] Metrics Summary:')
        print(f'  Train Accuracy: {train_acc:.4f}%')
        print(f'  Test Accuracy: {log_data["test_accuracy"]:.4f}%')
        print(f'  Correction Accuracy: {correction_acc:.4f}%')
        print(f'  Selection Precision: {selection_precision:.4f}%')
        print(f'  Epoch Time: {epoch_time:.2f}s')
        print(f'  Model Params: {model_params:,} ({model_params/1e6:.2f}M)')

    # 计算总训练时间（修复原错误逻辑）
    total_training_time = time.time() - total_training_start
    total_min = total_training_time // 60
    hour = total_min // 60
    min = total_min % 60
    sec = total_training_time % 60

    print('\nTraining complete in {:.0f}h {:.0f}m {:.0f}s'.format(
        hour, min, sec))
    print(f'Best Test Accuracy: {best_acc:.4f}% (Epoch {best_epoch+1})')
    print(f'Model Total Parameters: {model_params:,} ({model_params/1e6:.2f}M)')

    # 保存最终结果
    if config.get('save_result', True):
        config['algorithm'] = config['algorithm'] + args.model_name
        acc_np = np.array(acc_list) if acc_list else np.array([best_acc])
        nni.report_final_result(acc_np.mean())
        jsonfile = get_log_name(config, path=args.save_path)
        np.save(jsonfile.replace('.json', '.npy'), np.array(acc_all_list))
        save_results(config=config,
                     last_ten=acc_np,
                     best_acc=best_acc,
                     best_epoch=best_epoch,
                     jsonfile=jsonfile)
        
        # 保存参数量信息到单独文件（便于对比）
        params_log_filename = os.path.join(args.save_path, 'model_params_log.csv')
        if not os.path.exists(params_log_filename):
            with open(params_log_filename, 'w', newline='', encoding='utf-8') as f:
                writer = csv.DictWriter(f, fieldnames=['algorithm', 'dataset', 'noise_type', 'noise_percent', 'seed', 'total_params', 'params_million'])
                writer.writeheader()
        
        with open(params_log_filename, 'a', newline='', encoding='utf-8') as f:
            writer = csv.DictWriter(f, fieldnames=['algorithm', 'dataset', 'noise_type', 'noise_percent', 'seed', 'total_params', 'params_million'])
            writer.writerow({
                'algorithm': config['algorithm'],
                'dataset': config['dataset'],
                'noise_type': config['noise_type'],
                'noise_percent': config['percent'],
                'seed': config['seed'],
                'total_params': model_params,
                'params_million': model_params/1e6
            })


if __name__ == '__main__':
    main()
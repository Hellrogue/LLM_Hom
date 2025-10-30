import matplotlib.pyplot as plt
import re
import os

def parse_log_file(log_path):
    """解析训练日志文件，提取损失和BLEU分数"""
    train_losses = []
    dev_losses = []
    bleu_scores = []
    epochs = []
    
    with open(log_path, 'r', encoding='utf-8') as f:
        for line in f:
            # 匹配训练损失
            if 'Epoch:' in line and 'loss:' in line and 'Dev loss:' not in line:
                match = re.search(r'Epoch: (\d+), loss: ([\d.]+)', line)
                if match:
                    epoch = int(match.group(1))
                    loss = float(match.group(2))
                    epochs.append(epoch)
                    train_losses.append(loss)
            
            # 匹配开发集损失和BLEU分数
            elif 'Dev loss:' in line and 'Bleu Score:' in line:
                match = re.search(r'Epoch: (\d+), Dev loss: ([\d.]+), Bleu Score: ([\d.]+)', line)
                if match:
                    dev_loss = float(match.group(2))
                    bleu_score = float(match.group(3))
                    dev_losses.append(dev_loss)
                    bleu_scores.append(bleu_score)
    
    return epochs, train_losses, dev_losses, bleu_scores

def plot_training_curves(log_path, save_path=None):
    """绘制训练曲线"""
    epochs, train_losses, dev_losses, bleu_scores = parse_log_file(log_path)
    
    if not epochs:
        print("未找到训练数据")
        return
    
    # 创建子图
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(15, 5))
    
    # 绘制损失曲线
    ax1.plot(epochs, train_losses, 'b-', label='Training Loss', linewidth=2)
    ax1.plot(epochs, dev_losses, 'r-', label='Development Loss', linewidth=2)
    ax1.set_xlabel('Epoch')
    ax1.set_ylabel('Loss')
    ax1.set_title('Training and Development Loss')
    ax1.legend()
    ax1.grid(True, alpha=0.3)
    
    # 绘制BLEU分数曲线
    ax2.plot(epochs, bleu_scores, 'g-', label='BLEU Score', linewidth=2, marker='o')
    ax2.set_xlabel('Epoch')
    ax2.set_ylabel('BLEU Score')
    ax2.set_title('BLEU Score on Development Set')
    ax2.legend()
    ax2.grid(True, alpha=0.3)
    
    plt.tight_layout()
    
    if save_path:
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
        print(f"图表已保存到: {save_path}")
    
    plt.show()

def plot_all_experiments():
    """绘制所有实验（包括消融与正常训练）的BLEU对比（前15个epoch）"""
    experiment_files = [
        ('no_NoamOpt_no_LabelSmoothing', 'experiment/no_NoamOpt_no_LabelSmoothing_train.log'),
        ('no_NoamOpt_with_LabelSmoothing', 'experiment/no_NoamOpt_with_LabelSmoothing_train.log'),
        ('with_NoamOpt_no_LabelSmoothing', 'experiment/with_NoamOpt_no_LabelSmoothing_train.log'),
        ('with_NoamOpt_with_LabelSmoothing', 'experiment/with_NoamOpt_with_LabelSmoothing_train.log'), # 加入正常训练曲线
    ]

    plt.figure(figsize=(12, 8))

    for name, log_path in experiment_files:
        if os.path.exists(log_path):
            epochs, train_losses, dev_losses, bleu_scores = parse_log_file(log_path)
            if epochs:
                # 只画前15个epoch
                show_len = min(15, len(epochs))
                plt.plot(epochs[:show_len], bleu_scores[:show_len], label=f'{name} (BLEU)', linewidth=2, marker='o')

    plt.xlabel('Epoch')
    plt.ylabel('BLEU Score')
    plt.title('BLEU Score Comparison Across Different Configurations (First 15 Epochs)')
    plt.legend()
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.show()

if __name__ == "__main__":
    # 绘制单个实验的训练曲线
    log_file = "experiment/with_NoamOpt_no_LabelSmoothing_train.log"
    if os.path.exists(log_file):
        plot_training_curves(log_file, "training_curves.png")
    
    # 绘制所有实验的对比
    plot_all_experiments()

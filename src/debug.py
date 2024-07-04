import os
from Bio import SeqIO
import numpy as np

## 计算每一个ec 家族各有多少条序列
# def count_data_lines_in_fasta(directory):
#     # 存储每个文件的序列行数统计结果
#     file_line_counts = {}

#     # 遍历指定目录下的所有文件
#     for filename in os.listdir(directory):
#         # 检查文件是否为FASTA文件
#         if filename.endswith(".fasta") or filename.endswith(".fa"):
#             filepath = os.path.join(directory, filename)
#             with open(filepath, 'r') as file:
#                 count = 0
#                 for record in SeqIO.parse(file, "fasta"):
#                     # 每条记录（sequence）代表一行真实数据
#                     count += 1
#                 file_line_counts[filename] = count

#     return file_line_counts

# def calculate_statistics(line_counts):
#     counts = list(line_counts.values())
#     median_value = np.median(counts)
#     max_value = np.max(counts)
#     statistics = {
#         'mean': np.mean(counts),
#         'median': median_value,
#         'max': max_value,
#         'min': np.min(counts),
#         'total_files': len(counts),
#         'median_files': [filename for filename, count in line_counts.items() if count == median_value],
#         'max_files': [filename for filename, count in line_counts.items() if count == max_value]
#     }
#     return statistics

# # 使用示例
# directory = '/SAN/orengolab/cath_plm/ProFam/data/ec/ec_fastas'  # 将此路径替换为你的FASTA文件所在的目录
# line_counts = count_data_lines_in_fasta(directory)
# statistics = calculate_statistics(line_counts)


# # 打印统计结果
# print("\n统计结果：")
# print(f"平均值（Mean）：{statistics['mean']}")
# print(f"中位数（Median）：{statistics['median']}")
# print(f"最大值（Max）：{statistics['max']}")
# print(f"最小值（Min）：{statistics['min']}")
# print(f"文件总数（Total Files）：{statistics['total_files']}")
# print(f"中位数对应的文件（Median Files）：{statistics['median_files']}")
# print(f"最大行数对应的文件（Max Files）：{statistics['max_files']}")


## 切分数据
from Bio import SeqIO
import os
import math

def split_fasta(input_fasta, output_dir, num_files, min_sequences_per_file):
    # 读取所有序列
    sequences = list(SeqIO.parse(input_fasta, "fasta"))
    total_sequences = len(sequences)

    # 确保有足够的序列进行分割
    if total_sequences < num_files * min_sequences_per_file:
        raise ValueError("序列总数不足以分割成指定数量的文件")

    # 计算每个文件的序列数
    sequences_per_file = math.ceil(total_sequences / num_files)
    sequences_per_file = max(sequences_per_file, min_sequences_per_file)
    
    # 创建输出目录（如果不存在）
    os.makedirs(output_dir, exist_ok=True)

    for i in range(num_files):
        # 计算当前文件的起始和结束序列索引
        start_idx = i * sequences_per_file
        end_idx = start_idx + sequences_per_file
        if start_idx >= total_sequences:
            break
        
        # 提取当前文件的序列
        subset = sequences[start_idx:end_idx]
        
        # 写入新的FASTA文件
        output_fasta = os.path.join(output_dir, f"split_{i+1}.fasta")
        with open(output_fasta, "w") as output_handle:
            SeqIO.write(subset, output_handle, "fasta")

    print(f"成功将 {input_fasta} 分割成 {num_files} 个文件，保存在目录 {output_dir} 中。")

# 使用示例
input_fasta = '/SAN/orengolab/cath_plm/ProFam/data/ec/ec_fastas/2_7_7_6.fasta'  # 替换为你的输入FASTA文件路径
output_dir = '../data/overfitting_test/ec/2_7_7_6/'  # 替换为你希望保存输出文件的目录
num_files = 20
min_sequences_per_file = 5

split_fasta(input_fasta, output_dir, num_files, min_sequences_per_file)

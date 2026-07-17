import os
import pandas as pd


def save_to_excel(data_list, output_file):
    """
    将数据保存到 Excel 文件（支持追加模式）
    
    Args:
        data_list: 数据字典列表
        output_file: 输出文件路径
    """
    df = pd.DataFrame(data_list)
    if os.path.exists(output_file):
        existing_df = pd.read_excel(output_file)
        df = pd.concat([existing_df, df], ignore_index=True)
    df.to_excel(output_file, index=False)

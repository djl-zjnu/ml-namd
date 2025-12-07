import numpy as np

def check_data_in_range(npy_file, limit_file):  
    # 读取 limit.txt 文件，假设每行包含两个值：最小值和最大值，用空格分隔  
    with open(limit_file, 'r') as f:  
        limits = [list(map(float, line.split())) for line in f]  
      
    # 将 limits 转换为 numpy 数组，方便后续操作  
    # 假设 limits 是一个二维数组，每行有两个元素：[min_value, max_value]  
    limits = np.array(limits)  
      
    # 读取 .npy 文件  
    data = np.load(npy_file)  
    data = data.reshape(data.shape[0],-1)
      
    # 检查数据的每一行是否在 limits 指定的范围内  
    # 假设 data 的每一行与 limits 的每一行对应  
    # 如果 data 的行数多于 limits 的行数，则只检查到 limits 的最后一行  
    # 如果 data 的行数少于 limits 的行数，则可能会引发 IndexError，需要处理  
    in_range = True  
    for i in range(min(data.shape[0], limits.shape[0])):  
        row_data = data[i]  
        row_limits = limits[i]  
        # 检查当前行的每一个元素是否在对应列的最小值和最大值之间  
        if not all(row_limits[0] <= val <= row_limits[1] for val in row_data):  
            in_range = False  
            break  
      
    return in_range  

# 使用示例  
npy_file_path = 'add_soap_des_6_2_2.npy'
limit_file_path = 'limit.txt'  
result = check_data_in_range(npy_file_path, limit_file_path)  
print(f"All data rows are within the specified ranges: {result}")
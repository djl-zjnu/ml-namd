import numpy as np    
  
def calculate_outlier_ratio(data, k_percent,output_file = 'limit.txt'):  
    N_tot, D = data.shape  
    N_out = 0  
  
    low = []
    high = []
    for d in range(D):  # 遍历每个维度  
        sorted_data_d = np.sort(data[:, d])  
        num_elements = len(sorted_data_d)  
        k_index = int(np.floor(k_percent * num_elements))  
        G_L = sorted_data_d[k_index]  
        G_H = sorted_data_d[num_elements - k_index - 1]  
        low.append(G_L)
        high.append(G_H)

    for n in range(N_tot):
        is_outlier = False
        for i in range(D):
            if not(low[i] <= data[n,i] <= high[i]):
                is_outlier = True  # 标记为异常值  
                break  # 不需要继续检查其他维度，因为已经确定是异常值  
  
        if is_outlier:  # 如果标记为异常值，则增加N_out  
            N_out += 1  
  
    outlier_ratio = N_out / N_tot  
    print(f"k_percent: {k_percent},N_out:{N_out} outlier ratio: {outlier_ratio}") 

    # 将low和high列表写入文件  
    max_width = 20
    with open(output_file, 'w') as f:  
        for l, h in zip(low, high):  
            f.write(f"{l:>{max_width}}  {h:>{max_width}}\n")

    # 计算l和h的最大长度，确保它们至少占据相同的字符数
    max_len = max(max(len(str(l)), len(str(h))) for l, h in zip(low, high))

    # 使用max_len作为格式化宽度
    with open(output_file, 'w') as f:
        for l, h in zip(low, high):
            # 确保l和h的长度相同，不足的用空格填充
            l_str = str(l).ljust(max_len)
            h_str = str(h).ljust(max_len)
            f.write(f"{l_str}  {h_str}\n")
 
    return outlier_ratio
  
def find_best_k(data, k_range):  
    best_k = None  
    min_outlier_ratio = float('inf')  
      
    for k in k_range:  
        k = k/10000
        outlier_ratio = calculate_outlier_ratio(data, k)  
        if outlier_ratio < min_outlier_ratio:  
            min_outlier_ratio = outlier_ratio  
            best_k = k  
      
    return best_k, min_outlier_ratio  

# # #计算文章的data有多少在文章的limit外
# def cal_out():

#     #data:(131042,62)
#     data = np.loadtxt('./data.txt')
#     limit = np.loadtxt('./limit')
#     # print(limit.shape)

#     N_tot, D = data.shape  
#     N_out = 0

#     low = []
#     high = []

#     for a in limit:
#         high.append(a[0])
#         low.append(a[1])

#     for n in range(N_tot):
#         is_outlier = False
#         for i in range(D):
#             if not(low[i] <= data[n,i] <= high[i]):
#                 is_outlier = True  # 标记为异常值  
#                 break  # 不需要继续检查其他维度，因为已经确定是异常值  

#         if is_outlier:  # 如果标记为异常值，则增加N_out  
#             N_out += 1  

#     outlier_ratio = N_out / N_tot  
#     print(f"N_out:{N_out} outlier ratio: {outlier_ratio}") 
#     #N_out:556 outlier ratio: 0.0042429144854321515

# 查找新数据哪些不在训练集的置信区间
def cal_out():

    data = np.load('add_soap_des_6_2_2.npy')
    data = data.reshape(data.shape[0],-1)
    print(data.shape)
    limit = np.loadtxt('limit.txt')
    print(limit.shape)

    N_tot, D = data.shape  
    N_out = 0

    low = []
    high = []

    for a in limit:
        low.append(a[0])
        high.append(a[1])
    
    with open('outidx.txt','w') as outfile:
        for n in range(N_tot):
            is_outlier = False
            for i in range(D):
                if not(low[i] <= data[n,i] <= high[i]):
                    is_outlier = True  # 标记为异常值  
                    break  # 不需要继续检查其他维度，因为已经确定是异常值  

            if is_outlier:  # 如果标记为异常值，则增加N_out  
                N_out += 1  
                outfile.write(str(n))
                outfile.write('\n')


    outlier_ratio = N_out / N_tot  
    print(f"N_out:{N_out} outlier ratio: {outlier_ratio}") 

data = np.load('/home/djl-hgy/bpnn/newdata/checkdata2/alldata-nowronghop/soap_des_6_2_2.npy')
data = data.reshape(data.shape[0],-1)
print(data.shape)#(27018,945)

# # 设置k值的范围  
# k_range = range(1, 101)  # 从0.01%到1%  
  
# # 找到最佳的k值和对应的最小比例  
# best_k, min_outlier_ratio = find_best_k(data, k_range)  
# print(f"最佳的k值为: {best_k}%")  
# print(f"对应的最小不符合条件的行所占的比例为: {min_outlier_ratio:.4f}")

for k in range(10):
    k_percent = k / 10000
    calculate_outlier_ratio(data, k_percent)

k_percent = 1 / 10000
calculate_outlier_ratio(data, k_percent)#k_percent: 0.0001,N_out:1374 outlier ratio: 0.05085498556517877
# cal_out()



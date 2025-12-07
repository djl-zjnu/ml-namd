#将经过描述符计算的数据进行聚类
# import imp
from sklearn.cluster import KMeans  
import numpy as np  
import matplotlib.pyplot as plt 
import pandas as pd
from sklearn.decomposition import PCA 
import random
# 设置随机种子
np.random.seed(42)  # 你可以选择任何整数作为种子


def findk(data):
    k_range = range(1, 10)
    wcss = []
 
    # 在循环外部实例化KMeans，避免在每次迭代时都重新计算
    for k in k_range:
        kmeans = KMeans(n_clusters=k, init='k-means++', random_state=0)
        kmeans.fit(data)  # 只调用fit方法
        wcss.append(kmeans.inertia_)  # 获取聚类内平方和
 
    # 绘制肘部曲线
    plt.figure(figsize=(10, 6))
    plt.plot(k_range, wcss, marker='o', linestyle='-', color='b')
    plt.title('Elbow Method')
    plt.xlabel('Number of clusters')
    plt.ylabel('WCSS')
    plt.grid(True)
    # plt.savefig('elbow.png')
    plt.savefig('soap_elbow.png')
 

def clusterk(data):
    # 使用K-means算法进行聚类  
    n_clusters = 4  # 例如，你想要将数据聚成4类  
    kmeans = KMeans(n_clusters=n_clusters, random_state=1).fit(data)
    # 使用fit_predict方法同时拟合模型和预测簇标签  
    labels = kmeans.fit_predict(data) 

    # 获取每个原子结构的聚类标签  
    cluster_labels = kmeans.labels_  

    # 获取数据的维度  
    num_sample = data.shape[0] #shape[0]是行数
    num_features = data.shape[1]  # 假设每一列是一个特征  
    
    print(f"数据集中有{num_sample}个样本")
    print(f"数据集中有 {num_features} 个特征")
    
    # 打印聚类结果  
    for i, label in enumerate(cluster_labels):  
        print(f"Structure {i} belongs to cluster {label}")

    # 保存标签
    np.savetxt('cluster_label.dat', cluster_labels)

    # 将聚类结果保存到 CSV 文件中
    df = pd.DataFrame(data)
    df['label'] = labels
    df.to_csv('clustering_result.csv', index=False)




# 按比例选择数据
def select_data_by_cluster_proportion(data, labels, proportion):
    """
    从每个聚类类别中按比例选择数据。
    
    :param data: 数据数组 (numpy.ndarray)
    :param labels: 聚类标签数组 (numpy.ndarray)
    :param proportion: 每个类别的选择比例 (float, 0 <= proportion <= 1)
    :return: 选择后的数据 (numpy.ndarray), 选择后的数据索引 (list)
    """
    if data.shape[0] != len(labels):
        raise ValueError("data 和 labels 的长度不一致")

    selected_data = []
    selected_indices = []  # 用于记录选择的数据索引
    unique_labels = np.unique(labels)
    
    for label in unique_labels:
        # 获取当前类别的数据索引
        cluster_indices = np.where(labels == label)[0]
        # 计算需要选择的数量
        num_to_select = int(len(cluster_indices) * proportion)
        # 随机选择指定数量的数据索引
        selected_cluster_indices = np.random.choice(cluster_indices, num_to_select, replace=False)
        selected_indices.extend(selected_cluster_indices)
    
    # 根据索引选择数据
    selected_data = data[selected_indices]
    return selected_data, selected_indices


def select_data_by_indices(*data, indices):
    """
    根据索引从多个数据集中选择数据。
    
    :param data: 多个数据集 (numpy.ndarray)
    :param indices: 索引列表 (numpy.ndarray)
    :return: 选择后的数据集 (list of numpy.ndarray)
    """
    selected_data = [d[indices] for d in data]
    return selected_data

data = np.load('/home/djl-hgy/data_CH2NH_DEEPMP/allxyz-reslut/data_check/code_check/1.0_generate_des_der/soap622/soap_des_6_2_2.npy') #(num_molecular,num_atom,featuers)
# data = data.transpose(1,0,2)
# print(data.shape)
data = data.reshape(data.shape[0],-1)
# print(data.shape)
# pca = PCA(n_components=2)  # 降至二维  
# data_reduced = pca.fit_transform(data_reshaped)  
# print(data_reshaped.shape)

# findk(data)

# clusterk(data)

# 示例：从每个类别中选择 70% 的数据
proportion = 0.6
labels = pd.read_csv("cluster_label.dat",header=None,dtype = int)
# 确保 labels 是一维数组
labels = np.squeeze(labels)

# # 检查 data 和 labels 的形状
print("data shape:", data.shape)
print("labels shape:", labels.shape)
selected_data, selected_indices = select_data_by_cluster_proportion(data, labels, proportion)
np.savetxt('selected_indices.dat', selected_indices, fmt='%d')
# selected_data = selected_data.reshape(selected_data.shape[0],5,-1)
# selected_data = selected_data.transpose(1,0,2)

# print("Selected data shape:", selected_data.shape)
# print("Selected indices:", selected_indices)
# print(selected_indices[100])

# energys0 = np.load('/home/djl-hgy/data_CH2NH_DEEPMP/allxyz-reslut/data_check/code_check/1.0_generate_des_der/soap622/energy_s0_eV.npy')
# # print(energys0[12296])
# energys1 = np.load('/home/djl-hgy/data_CH2NH_DEEPMP/allxyz-reslut/data_check/code_check/1.0_generate_des_der/soap622/energy_s1_eV.npy')
# # print(energys1[12296])
# forces0 = np.load('/home/djl-hgy/data_CH2NH_DEEPMP/allxyz-reslut/data_check/code_check/1.0_generate_des_der/soap622/force_s0_eV_ang.npy')
# forces1 = np.load('/home/djl-hgy/data_CH2NH_DEEPMP/allxyz-reslut/data_check/code_check/1.0_generate_des_der/soap622/force_s1_eV_ang.npy')
# # print(grads1.shape)
# der = np.load('/home/djl-hgy/data_CH2NH_DEEPMP/allxyz-reslut/data_check/code_check/1.0_generate_des_der/soap622/soap_der_6_2_2.npy')
# # der = der.transpose(1,0,2,3,4)
# # print(energys0.shape)
# # print(energys1.shape)
# # print(grads0.shape)
# # print(grads1.shape)
# # print(der.shape)

# # 示例调用
# selected_data1, selected_data2 ,selected_data3, selected_data4, selected_data5 = select_data_by_indices(
#     energys0, energys1, forces0, forces1, der, indices=selected_indices)

# print(selected_data1[100])
# print(selected_data2[100])

# np.save('energy_s0_eV_after_cluster.npy',selected_data1)
# np.save('energy_s1_eV_after_cluster.npy',selected_data2)
# np.save('force_s0_eV_ang_after_cluster.npy',selected_data3)
# np.save('force_s1_eV_ang_after_cluster.npy',selected_data4)
# selected_data5 = selected_data5.transpose(1,0,2,3,4)
# np.save('der_after_cluster_trans.npy',selected_data5)

# # 输出结果
# print("Selected data1 shape:", selected_data1.shape)
# print("Selected data2 shape:", selected_data2.shape)
# print("Selected data3 shape:", selected_data3.shape)
# print("Selected data4 shape:", selected_data4.shape)
# print("Selected data5 shape:", selected_data5.shape)

# # 检查是否对应
# print('聚类后：')
# enes0 = np.load('energy_s0_eV_after_cluster.npy')
# print(enes0.shape)
# print(enes0[-100])
# enes1 = np.load('energy_s1_eV_after_cluster.npy')
# print(enes1.shape)
# print(enes1[-100])
# grads0 = np.load('force_s0_eV_ang_after_cluster.npy')
# print(grads0.shape)
# print(grads0[-100])
# grads1 = np.load('force_s1_eV_ang_after_cluster.npy')
# print(grads1.shape)
# print(grads1[-100])
# des = np.load('des_after_cluster_trans.npy')
# des = des.transpose(1,0,2)
# print(des.shape)
# print(des[-100])
# der = np.load('der_after_cluster_trans.npy')
# der = der.transpose(1,0,2,3,4)
# print(der.shape)
# print(der[-100])

# enes0_org = np.load('/home/djl-hgy/data_CH2NH_DEEPMP/allxyz-reslut/data_check/code_check/1.0_generate_des_der/soap622/energy_s0_eV.npy')
# enes1_org = np.load('/home/djl-hgy/data_CH2NH_DEEPMP/allxyz-reslut/data_check/code_check/1.0_generate_des_der/soap622/energy_s1_eV.npy')
# forces0_org = np.load('/home/djl-hgy/data_CH2NH_DEEPMP/allxyz-reslut/data_check/code_check/1.0_generate_des_der/soap622/force_s0_eV_ang.npy')
# forces1_org = np.load('/home/djl-hgy/data_CH2NH_DEEPMP/allxyz-reslut/data_check/code_check/1.0_generate_des_der/soap622/force_s1_eV_ang.npy')
# des_org = np.load('/home/djl-hgy/data_CH2NH_DEEPMP/allxyz-reslut/data_check/code_check/1.0_generate_des_der/soap622/soap_des_6_2_2.npy')
# der_org = np.load('/home/djl-hgy/data_CH2NH_DEEPMP/allxyz-reslut/data_check/code_check/1.0_generate_des_der/soap622/soap_der_6_2_2.npy')

# target_value = enes0[-100]
# idx = np.where(enes0_org == target_value)[0]
# print('聚类前：')
# print(enes0_org[idx])
# print(enes1_org[idx])
# print(forces0_org[idx])
# print(forces1_org[idx])

# print(des_org[idx])
# print(der_org[idx])

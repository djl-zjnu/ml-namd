#处理初始数据
import glob  
import os  
import numpy as np  
import ase  
from ase import io
from ase.build import molecule
from dscribe.descriptors import SOAP 
from dscribe.descriptors import ACSF
from dscribe.descriptors import CoulombMatrix

import matplotlib.pyplot as plt
from scipy.interpolate import Rbf


#将坐标文件分为xyz文件，方便输入dscribe获得描述符
def split_xyz_file(input_filename, tol_num ,prefix='/home/djl-hgy/data_CH2NH_DEEPMP/allxyz-reslut/data_check/code_check/TRAJECTORIES/outxyz2/result/collect/output'):  
    """  
    将XYZ文件按每17行分割成多个文件。  
  
    :param input_filename: 输入的XYZ文件名  
    :param prefix: 输出文件的名称前缀  
    """  
    # 跟踪当前正在写入的文件  
    current_file = None  
    current_file_index = 0  
  
    # 打开输入文件  
    with open(input_filename, 'r') as raw_file:  
        # 遍历输入文件的每一行  
        for line_num, line in enumerate(raw_file):  
            # 5个原子+2 = 7，则每7行打开一个新文件  
            if line_num % 8 == 0:  
                # 如果当前文件已打开，则关闭它  
                if current_file is not None:  
                    current_file.close()  
                
                if current_file_index == tol_num:
                    break

                # 创建新的输出文件名  
                output_filename = f"{prefix}{current_file_index}.xyz"  
                  
                # 打开新的输出文件  
                current_file = open(output_filename, 'a')  
                current_file_index += 1     
  
            # 将当前行写入当前文件  
            if current_file is not None:  
                current_file.write(line)

  
    # 确保在退出前关闭最后一个文件（如果有的话）  
    if current_file is not None:  
        current_file.close()  
  
# input_filename = '/home/djl-hgy/data_CH2NH_DEEPMP/allxyz-reslut/data_check/code_check/TRAJECTORIES/outxyz2/result/collect/molecules_with_index_after_del2.xyz'    
# split_xyz_file(input_filename, 10000000)

def trans_coord():
    scale_factor = 1.889726124668  #单位转换的乘数，将坐标单位从ang转换为bohr

    #加载所有xyz文件
    for i in range(12831):
        input_file = '/home/djl-hgy/data_CH2NH_DEEPMP/allxyz-reslut/data_check/code_check/TRAJECTORIES/outxyz2/result/collect/xyz2/output'+str(i)+'.xyz' # 假设这是你的 XYZ 文件名  
        output_file = '/home/djl-hgy/data_CH2NH_DEEPMP/allxyz-reslut/data_check/code_check/TRAJECTORIES/outxyz2/result/collect/xyz2/output'+str(i)+'_trans.xyz'  # 输出文件名  
        
        with open(input_file, 'r') as infile, open(output_file, 'w') as outfile:  
            outfile.write('5\n')
            outfile.write('Bohr\n')
            lines = infile.readlines()  
            for line in lines[2:7]:  
                # 拆分行以获取原子符号和坐标值  
                parts = line.split()  
                atom = parts[0]  
                x, y, z = map(float, parts[1:4])  
                
                # 乘以常数  
                x_scaled = x * scale_factor  
                y_scaled = y * scale_factor  
                z_scaled = z * scale_factor  

                # 格式化输出，保留足够的精度  
                outfile.write(f"{atom:2s} {x_scaled:.6f} {y_scaled:.6f} {z_scaled:.6f}\n")  
        
        print(f"Scaled coordinates have been written to {output_file}")

# trans_coord()

#将处理好的xyz文件使用dscribe进行作用，产生描述符及其偏导
def soap():
    # 创建一个空列表来存储读取的 Atoms 对象  
    atoms_list = []  
    #xyz文件总数
    num = 12831
    data_dir = "/home/djl-hgy/data_CH2NH_DEEPMP/allxyz-reslut/data_check/code_check/TRAJECTORIES/outxyz2/result/collect/xyz2/"

    # 按顺序获取目录中所有的 XYZ 文件名  
    for i in range(num):
        xyz_file = 'output' + str(i) + '_trans.xyz'
        file = data_dir + xyz_file
        atoms = ase.io.read(file)
        atoms_list.append(atoms) 
        print(xyz_file+' read over')
    

    # 初始化描述符 以SOAP描述符为例  
    species = atoms.get_chemical_symbols()
    r_cut = 6
    n_max = 2
    l_max = 2

    # Setting up the SOAP descriptor
    soap = SOAP(
        species=species,
        periodic=False,
        r_cut=r_cut,
        n_max=n_max,
        l_max=l_max,
        sparse=False,   # 如果支持，可以尝试稀疏模式
    )

    traj = atoms_list

    derivatives, descriptors = soap.derivatives(
        traj,
    #     # centers=[[[0, 0, 0]]] * len(r),
        method="analytical"
    )
    #保存默认值
    np.save(data_dir+"soap_des_6_2_2.npy", descriptors)
    np.save(data_dir+"soap_der_6_2_2.npy", derivatives)
    des = np.load(data_dir+'soap_des_6_2_2.npy')
    print('des')
    print(des.shape)
    der = np.load(data_dir+'soap_der_6_2_2.npy')
    print('der')
    print(der.shape)
    # des = des.transpose(1,0,2)
    # der = der.transpose(1,0,2,3,4)
    # print('des trans')
    # print(des.shape)
    # print('der trans')
    # print(der.shape)

    # np.save('soap_des_6_3_2_trans.npy',des)
    # np.save('soap_der_6_3_2_trans.npy',der)

# soap()

def soap_batch(batch_size=100):
    atoms_list = []
    num = 1
    data_dir = "single-xyz/"
    for i in range(num):
        xyz_file = 'output' + str(i) + '_trans.xyz'
        file = data_dir + xyz_file
        atoms = ase.io.read(file)
        atoms_list.append(atoms)
        print(xyz_file + ' read over')

    species = atoms.get_chemical_symbols()
    r_cut = 7
    n_max = 2
    l_max = 2

    soap = SOAP(
        species=species,
        periodic=False,
        r_cut=r_cut,
        n_max=n_max,
        l_max=l_max,
        sparse=False,
    )

    # 分批处理
    for start in range(0, num, batch_size):
        end = min(start + batch_size, num)
        batch_atoms = atoms_list[start:end]
        derivatives, descriptors = soap.derivatives(
            batch_atoms,
            method="analytical"
        )
        # 保存每一批
        np.savez_compressed(f"soap_des_7_2_2_batch_{start}_{end}.npz", descriptors=descriptors.astype(np.float32))
        np.savez_compressed(f"soap_der_7_2_2_batch_{start}_{end}.npz", derivatives=derivatives.astype(np.float32))
        
        # 保存每一批 descriptors
        des_trans = descriptors.transpose(1, 0, 2)  # (atom, batch, feature)
        np.savez_compressed(f"soap_des_7_2_2_batch_{start}_{end}_trans.npz", descriptors=des_trans.astype(np.float32))

        # 保存每一批 derivatives
        der_trans = derivatives.transpose(1, 0, 2, 3, 4)  # (atom, batch, atom, 3, feature)
        np.savez_compressed(f"soap_der_7_2_2_batch_{start}_{end}_trans.npz", derivatives=der_trans.astype(np.float32))
        print(f"Batch {start}-{end} saved.")
        
# # 调用时可指定 batch_size，比如 100 或 200
# soap_batch(batch_size=10000)


#将基态和激发态能量分开 并转换为npy格式
#奇数行是基态能量 偶数行是激发态能量
def split_energy(input_file_name, num):

    with open(input_file_name, 'r') as file:
        lines = file.readlines()
        
    s0_lines = []
    s1_lines = []

    for index,line in enumerate(lines):
        if index % 2 == 0 and len(s0_lines) < num:
            s0_lines.append(line)
        else:
            s1_lines.append(line)

    # if len(s0_lines) >= num:
    #     s0_lines = s0_lines[:100]
    # if len(s1_lines) >= num:
    #     s1_lines = s1_lines[:100]

    with open('/home/djl-hgy/data_CH2NH_DEEPMP/allxyz-reslut/data_check/code_check/TRAJECTORIES/outxyz2/result/collect/energy_s0.dat', 'w') as new_s0_file:
        new_s0_file.writelines(s0_lines)
    with open('/home/djl-hgy/data_CH2NH_DEEPMP/allxyz-reslut/data_check/code_check/TRAJECTORIES/outxyz2/result/collect/energy_s1.dat', 'w') as new_s1_file:
        new_s1_file.writelines(s1_lines)
    
    #转换单位和格式
    s0_data = np.loadtxt('/home/djl-hgy/data_CH2NH_DEEPMP/allxyz-reslut/data_check/code_check/TRAJECTORIES/outxyz2/result/collect/energy_s0.dat', dtype=np.float64)
    # new_s0_data = (s0_data-(-343.771743))*627.51
    np.save('/home/djl-hgy/data_CH2NH_DEEPMP/allxyz-reslut/data_check/code_check/TRAJECTORIES/outxyz2/result/collect/energy_s0.npy',s0_data)

    s1_data = np.loadtxt('/home/djl-hgy/data_CH2NH_DEEPMP/allxyz-reslut/data_check/code_check/TRAJECTORIES/outxyz2/result/collect/energy_s1.dat', dtype=np.float64)
    # new_s1_data = (s1_data-(-343.771743))*627.51
    np.save('/home/djl-hgy/data_CH2NH_DEEPMP/allxyz-reslut/data_check/code_check/TRAJECTORIES/outxyz2/result/collect/energy_s1.npy',s1_data)

# split_energy('/home/djl-hgy/data_CH2NH_DEEPMP/allxyz-reslut/data_check/code_check/TRAJECTORIES/outxyz2/result/collect/ENERGY_NEW.dat', 10000000)

def split_grad():

    s0_grad = np.loadtxt('/home/djl-hgy/data_CH2NH_DEEPMP/allxyz-reslut/data_check/code_check/TRAJECTORIES/outxyz2/result/collect/grad_s0_after_del2.dat',dtype=np.float64)
    # s0_grad_1 = s0_grad*627.51/0.5291772086
    s0_grad_2 = -s0_grad
    # print(s0_grad_2.shape)
    s0_grad_3 = s0_grad_2.reshape(-1,5,3)
    print(s0_grad_3.shape)
    np.save('/home/djl-hgy/data_CH2NH_DEEPMP/allxyz-reslut/data_check/code_check/TRAJECTORIES/outxyz2/result/collect/grad_s0_after_del2.npy',s0_grad_3)
    
    s1_grad = np.loadtxt('/home/djl-hgy/data_CH2NH_DEEPMP/allxyz-reslut/data_check/code_check/TRAJECTORIES/outxyz2/result/collect/grad_s1_after_del2.dat',dtype=np.float64)
    # s1_grad_1 = s1_grad*627.51/0.5291772086
    s1_grad_2 = -s1_grad
    # print(s1_grad_2.shape)
    s1_grad_3 = s1_grad_2.reshape(-1,5,3)
    np.save('/home/djl-hgy/data_CH2NH_DEEPMP/allxyz-reslut/data_check/code_check/TRAJECTORIES/outxyz2/result/collect/grad_s1_after_del2.npy',s1_grad_3)

# split_grad()

def create_cm():
    # 创建一个空列表来存储读取的 Atoms 对象  
    atoms_list = []  

    # 按顺序获取目录中所有的 XYZ 文件名  
    for i in range(100):
        xyz_file =os.path.join('single-xyz', 'output' + str(i) + '_trans.xyz')
        atoms = ase.io.read(xyz_file)
        atoms_list.append(atoms) 
        print('output' + str(i) + '_trans.xyz'+' read over')

    # Setting up the CM descriptor
    cm = CoulombMatrix(n_atoms_max=5)

    # Create CM output for the system
    derivatives,descriptors =[],[]
    for atom in atoms_list:
        print(atoms_list.index(atom))
        derivative,descriptor = cm.derivatives(atom)
        descriptors.append(descriptor)
        derivatives.append(derivative)
    
    np.save('cm_des_test.npy',descriptors)
    np.save('cm_der_test.npy',derivatives)

# create_cm()

def acsf():
    # 创建一个空列表来存储读取的 Atoms 对象  
    atoms_list = []  

    # 按顺序获取目录中所有的 XYZ 文件名  
    for i in range(0,130997):
        xyz_file =os.path.join('single-xyz', 'output' + str(i) + '.xyz') 
        # print(xyz_file)
        atoms = ase.io.read(xyz_file)
        atoms_list.append(atoms) 
        print('output' + str(i) + '.xyz'+' read over')

    species = atoms.get_chemical_symbols()

    # Setting up the ACSF descriptor
    acsf = ACSF(
        species=species,
        r_cut=6.0,
    )

    # water = molecule("H2O")

    # Create MBTR output for the hydrogen atom at index 1
    derivatives,descriptors =[],[]
    for atom in atoms_list:
        print(atoms_list.index(atom))
        derivative,descriptor = acsf.derivatives(atom, attach=True)
        descriptors.append(descriptor)
        derivatives.append(derivative)

    np.save('acsf_des.npy',descriptors)
    np.save('acsf_der.npy',derivatives)
    #交换维度，因为要以原子为单位输入bpnn
    des = np.load('acsf_des.npy')
    der = np.load('acsf_der.npy')
    des = des.transpose(1,0,2)
    der = der.transpose(1,0,2,3,4)
    print(des.shape)
    print(der.shape)
    np.save('acsf_des_trans.npy',des)
    np.save('acsf_der_trans.npy',der)

def convert_energy(energy_hartree, reference_hartree=None):
    """
    将能量从Hartree单位转换为eV，并可选择减去参考值
    
    参数:
        energy_hartree: Hartree单位的能量值(标量、列表或numpy数组)
        reference_hartree: 参考能量值(同样以Hartree为单位)，如果不提供则不减去参考值
    
    返回:
        转换后的能量值(以eV为单位)
    """
    # Hartree到eV的转换因子 (精确值)
    HARTREE_TO_EV = 27.211386245988
    
    # 如果提供了参考值，先减去参考值
    if reference_hartree is not None:
        # 确保参考值和输入能量是相同类型
        if isinstance(energy_hartree, (list, np.ndarray)) and not isinstance(reference_hartree, (list, np.ndarray)):
            # 如果输入是数组而参考值是标量，则减去整个数组
            energy_hartree = np.array(energy_hartree) - reference_hartree
        else:
            # 否则直接相减
            energy_hartree = energy_hartree - reference_hartree
    
    # 转换为eV
    energy_ev = energy_hartree * HARTREE_TO_EV
    
    return energy_ev
    
def force_hartree_bohr_to_ev_angstrom(force_hb):
    """
    将受力从 Hartree/Bohr 转换为 eV/Å。

    Parameters
    ----------
    force_hb : array_like, shape (..., natoms, 3)
        输入力，单位 Hartree/Bohr。
        可以是 list / numpy.ndarray / torch.Tensor（会自动转成 ndarray）。

    Returns
    -------
    force_eva : ndarray, shape (..., natoms, 3)
        转换后的力，单位 eV/Å。
    """
    HARTREE_TO_EV  = 27.211386245988  # 1 Hartree = 27.211386245988 eV
    BOHR_TO_ANG    = 0.529177210903    # 1 Bohr   = 0.529177210903 Å
    
    force_hb = np.asarray(force_hb, dtype=float)
    return force_hb * (HARTREE_TO_EV / BOHR_TO_ANG)

# energy_s0 = np.loadtxt('/home/djl-hgy/data_CH2NH_DEEPMP/allxyz-reslut/data_check/code_check/TRAJECTORIES/outxyz2/result/collect/energy_s0_after_del2.dat')
# reference = -93.97516035
# energy_s0_eV = convert_energy(energy_s0, reference)
# np.save('/home/djl-hgy/data_CH2NH_DEEPMP/allxyz-reslut/data_check/code_check/TRAJECTORIES/outxyz2/result/collect/energy_s0_eV2.npy', energy_s0_eV)
# print('转换前：',energy_s0[0])
# print('转换后：',energy_s0_eV[0])

# energy_s1 = np.loadtxt('/home/djl-hgy/data_CH2NH_DEEPMP/allxyz-reslut/data_check/code_check/TRAJECTORIES/outxyz2/result/collect/energy_s1_after_del2.dat')
# reference = -93.97516035
# energy_s1_eV = convert_energy(energy_s1, reference)
# np.save('/home/djl-hgy/data_CH2NH_DEEPMP/allxyz-reslut/data_check/code_check/TRAJECTORIES/outxyz2/result/collect/energy_s1_eV2.npy', energy_s1_eV)
# print('转换前：',energy_s1[0])
# print('转换后：',energy_s1_eV[0])

# force_s0 = np.load('/home/djl-hgy/data_CH2NH_DEEPMP/allxyz-reslut/data_check/code_check/TRAJECTORIES/outxyz2/result/collect/grad_s0_after_del2.npy')
# force_s0_eV_ang = force_hartree_bohr_to_ev_angstrom(force_s0)
# np.save('/home/djl-hgy/data_CH2NH_DEEPMP/allxyz-reslut/data_check/code_check/TRAJECTORIES/outxyz2/result/collect/force_s0_eV_ang2.npy',force_s0_eV_ang)
# print('转换前：',force_s0[0])
# print('转换后：',force_s0_eV_ang[0])

# force_s1 = np.load('/home/djl-hgy/data_CH2NH_DEEPMP/allxyz-reslut/data_check/code_check/TRAJECTORIES/outxyz2/result/collect/grad_s1_after_del2.npy')
# force_s1_eV_ang = force_hartree_bohr_to_ev_angstrom(force_s1)
# np.save('/home/djl-hgy/data_CH2NH_DEEPMP/allxyz-reslut/data_check/code_check/TRAJECTORIES/outxyz2/result/collect/force_s1_eV_ang2.npy',force_s1_eV_ang)
# print('转换前：',force_s1[0])
# print('转换后：',force_s1_eV_ang[0])

# acsf()

# energy = np.load('energy_s0.npy')  # shape: (num_samples,)
# force = np.load('grad_s0.npy')     # shape: (num_samples, 5, 3)
# batch_size = 10000
# num = energy.shape[0]

# for start in range(0, num, batch_size):
#     end = min(start + batch_size, num)
#     np.savez_compressed(f'energy_s0_batch_{start}_{end}.npz', energy=energy[start:end])
#     np.savez_compressed(f'grad_s0_batch_{start}_{end}.npz', force=force[start:end])
    
# energy = np.load('energy_s1.npy')  # shape: (num_samples,)
# force = np.load('grad_s1.npy')     # shape: (num_samples, 5, 3)
# batch_size = 10000
# num = energy.shape[0]

# for start in range(0, num, batch_size):
#     end = min(start + batch_size, num)
#     np.savez_compressed(f'energy_s1_batch_{start}_{end}.npz', energy=energy[start:end])
#     np.savez_compressed(f'grad_s1_batch_{start}_{end}.npz', force=force[start:end])

# enes1 = np.load('energy_s1.npy')
# print(enes1[0])
# grad0 = np.load('grad_s0.npy')
# print(grad0[0])
# print(grad0[-1])
# grad1 = np.load('grad_s1.npy')
# print(grad1[0])
# print(grad1[-1])
# des = np.load("soap_des_6_2_2_trans.npy")
# for i in range(des.shape[0]):
#     print(f"Atom type {i}:")
#     print(des[i, 1614, :])
# der = np.load("soap_der_6_2_2_trans.npy")
# for i in range(der.shape[0]):
#     print(f"Atom type {i}:")
#     print(der[i, 1614, :,:,:])
# des = np.load('soap_des_6_2_2.npy')
# der = np.load('soap_der_6_2_2.npy')#(100,5,3,25)
# print(des.shape)
# print(der.shape)
# des = des.reshape(-1,5,5)
# des = des.transpose(1,0,2)
# der = der.transpose(0,3,1,2)
# der = der.reshape(-1,5,5,5,3)
# der = der.transpose(1,0,3,4,2)
# np.save('cm_des_trans.npy',des)
# np.save('cm_der_trans.npy',der)
# print(des.shape)
# print(der.shape)
# der = np.load('soap_der_6_2_2.npy')#(分子数，原子数，原子，3，特征数)（130997，5，5，3，63） (5,130997,5,3,63)
# print(der.shape)
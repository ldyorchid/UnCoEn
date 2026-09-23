import numpy as np
import scipy.interpolate
import matplotlib.pyplot as plt

def BD_PSNR(R2, PSNR2,R1, PSNR1,  piecewise=0):    #R：有一定的重叠区域
    lR1 = np.log(R1)
    lR2 = np.log(R2)

    PSNR1 = np.array(PSNR1)
    PSNR2 = np.array(PSNR2)

    p1 = np.polyfit(lR1, PSNR1, 3)
    p2 = np.polyfit(lR2, PSNR2, 3)

    # Integration interval
    min_int = min(min(lR1), min(lR2))
    max_int = max(max(lR1), max(lR2))
    print('min:', min_int, 'max', max_int)

    # Find integral
    if piecewise == 0:
        p_int1 = np.polyint(p1)
        p_int2 = np.polyint(p2)

        int1 = np.polyval(p_int1, max_int) - np.polyval(p_int1, min_int)
        int2 = np.polyval(p_int2, max_int) - np.polyval(p_int2, min_int)
    else:
        lin = np.linspace(min_int, max_int, num=100, retstep=True)
        interval = lin[1]
        samples = lin[0]
        v1 = scipy.interpolate.pchip_interpolate(np.sort(lR1), PSNR1[np.argsort(lR1)], samples)
        v2 = scipy.interpolate.pchip_interpolate(np.sort(lR2), PSNR2[np.argsort(lR2)], samples)
        int1 = np.trapz(v1, dx=interval)
        int2 = np.trapz(v2, dx=interval)

    # Find average difference
    avg_diff = (int2 - int1) / (max_int - min_int)

    return avg_diff

def BD_RATE(R2, PSNR2,R1, PSNR1,  piecewise=0):      #两个编码器的PSNR范围需要有重叠部分
    lR1 = np.log(R1)    #取自然对数
    lR2 = np.log(R2)

    # Rate method
    p1 = np.polyfit(PSNR1, lR1, 3)    #使用三次多项式拟合PSNR和ln(R)的关系
    p2 = np.polyfit(PSNR2, lR2, 3)

    # Integration interval
    min_int = max(min(PSNR1), min(PSNR2))
    max_int = min(max(PSNR1), max(PSNR2))
    print('min:',min_int,'max',max_int)


    # Find integral
    if piecewise == 0:   #使用多项式积分
        p_int1 = np.polyint(p1)    #多项式p1进行不定积分
        p_int2 = np.polyint(p2)
        # print(p_int1,p_int2)
        int1 = np.polyval(p_int1, max_int) - np.polyval(p_int1, min_int)     #计算多项式p_int1 在区间 [min_int, max_int] 上的定积分
        int2 = np.polyval(p_int2, max_int) - np.polyval(p_int2, min_int)
    else:    #使用分段插值（PCHIP）和梯形法积分
        lin = np.linspace(min_int, max_int, num=100, retstep=True)
        interval = lin[1]
        samples = lin[0]
        v1 = scipy.interpolate.pchip_interpolate(np.sort(PSNR1), lR1[np.argsort(PSNR1)], samples)
        v2 = scipy.interpolate.pchip_interpolate(np.sort(PSNR2), lR2[np.argsort(PSNR2)], samples)
        int1 = np.trapz(v1, dx=interval)
        int2 = np.trapz(v2, dx=interval)

    # Find average difference
    avg_exp_diff = (int2 - int1) / (max_int - min_int)     #好的-坏的:
    print('avg_exp_diff:',avg_exp_diff)
    avg_diff = (np.exp(avg_exp_diff) - 1) * 100

    return avg_diff



import numpy as np
bpp_jpeg = np.array([0.155, 0.159, 0.163 ,0.169, 0.195 ,0.237 ,0.258 ])
bpp_bpg = np.array([0.065 ,0.108 ,0.126 ,0.176 ,0.207,0.243,0.277 ])
bpp_webp = np.array([0.077,0.084 ,0.121 ,0.169 ,0.195 ,0.239 ,0.277 ])
bpp_jpeg2000 = np.array([0.064 ,0.094 ,0.127 ,0.167 ,0.214 ,0.233 ,0.262 ])
bpp_hevc = np.array([0.076, 0.106 ,0.124 ,0.173 ,0.203 ,0.235 ,0.269 ])
bpp_vvc = np.array([0.078 ,0.108 ,0.125 ,0.170 ,0.197 ,0.228 ,0.261 ])

# ----------------------------------------------------------------------------------------------------------
# L3FMamba 数据
psnr_bpg_L3F = np.array([17.360 ,17.564, 17.629 ,17.765 ,17.806 ,17.848 ,17.870 ])
psnr_webp_L3F = np.array([13.737 ,13.743 ,13.835 ,13.891 ,13.909 ,13.909 ,13.926 ])
psnr_jpeg_L3F = np.array([10.102 ,11.903 ,10.811 ,11.962 ,13.407 ,13.486 ,13.590 ])
psnr_jpeg2000_L3F = np.array([13.405 ,13.436 ,13.449, 13.611, 13.893 ,13.884, 13.930 ])
psnr_hevc_L3F = np.array([17.267 ,17.459 ,17.521 ,17.638 ,17.697 ,17.754 ,17.781 ])
psnr_vvc_L3F = np.array([17.391 ,17.619 ,17.699 ,17.870 ,17.970 ,18.045, 18.119 ])
# ------------------------------------------------------------------------------------------------------------
# # DCUNet 数据
psnr_bpg_dcunet = np.array([17.631 ,17.864 ,17.902 ,18.050 ,18.141 ,18.194 ,18.256 ])
psnr_webp_dcunet = np.array([13.468 ,13.456 ,13.475 ,13.494,    13.480 ,13.502 ,13.504 ])
psnr_jpeg_dcunet = np.array([10.844 ,11.794 ,11.063 ,12.147 ,13.543 ,13.605 ,13.707 ])
psnr_jpeg2000_dcunet = np.array([13.321 ,13.225 ,13.355 ,13.475 ,13.717 ,13.722 ,13.770 ])
psnr_hevc_dcunet = np.array([17.657 ,17.776, 17.851 ,17.964 ,18.041 ,18.106 ,18.181 ])
psnr_vvc_dcunet = np.array([ 17.935 ,18.107 ,18.158 ,18.289 ,18.356 ,18.436 ,18.495 ])

# ------------------------------------------------------------------------------------------------------------
# # DCUNet 数据
psnr_bpg_SS_UIE = np.array([16.745, 16.988 ,17.050, 17.168, 17.219, 17.264, 17.292 ])
psnr_webp_SS_UIE = np.array([14.632, 14.643, 14.697 ,14.746, 14.766, 14.791,14.811  ])
psnr_jpeg_SS_UIE = np.array([13.973, 14.004, 14.141, 14.204, 14.635, 14.701, 14.740   ])
psnr_jpeg2000_SS_UIE = np.array([14.565, 14.620, 14.667, 14.693, 14.731, 14.733, 14.740])
psnr_hevc_SS_UIE = np.array([ 17.237,17.336, 17.378 ,17.476, 17.513, 17.545, 17.571 ])
psnr_vvc_SS_UIE = np.array([17.118, 17.253, 17.309, 17.403, 17.450, 17.489, 17.533  ])


psnr_bpg_SMDR_IS = np.array([16.908, 17.265 ,17.356 ,17.515 ,17.588 ,17.669 ,17.724 ])
psnr_webp_SMDR_IS = np.array([12.463, 12.468, 12.477, 12.480 ,12.481, 12.491, 12.498,  ])   
psnr_jpeg_SMDR_IS = np.array([12.003, 12.135, 12.196 ,12.310 ,12.454 ,12.527 ,12.806, ])
psnr_jpeg2000_SMDR_IS = np.array([12.459,12.505, 12.595, 12.624, 12.704, 12.785, 12.835 ])
psnr_vvc_SMDR_IS = np.array([17.532, 17.678, 17.739, 17.844, 17.891, 17.937, 17.994]) #有问题
psnr_hevc_SMDR_IS = np.array([17.219, 17.368, 17.463, 17.628, 17.678, 17.638, 17.782 ]) #有问题


# SADN数据
bpp_sadn= np.array([0.061,0.084,0.111 ,0.160 ,0.208 ,0.256,0.266])
psnr_sadn = np.array([18.458,18.558 ,18.779 ,18.883 ,19.016 ,19.126,19.247])

# GACN数据
bpp_gacn = np.array([0.079,0.107, 0.163 ,0.234, 0.307,0.361, 0.428])
psnr_gacn = np.array([18.588,18.691, 18.846 ,18.959 ,19.046 ,19.188 ,19.302])

# PMFC-LLC L3F 数据
bpp_UW = np.array([0.060 ,0.077 ,0.110 ,0.154 ,0.181,0.225,0.246])
psnr_UW = np.array([19.287, 19.758 ,19.909,20.021 ,20.178,20.281,20.431])



# # 设置图形的线宽
# LineWidth = 1.5
#
# plt.rcParams.update({
#     'font.size': 9,          # 全局默认字号
#     'font.family': 'serif',
#     'font.serif': ['Times New Roman'],
#     'axes.titlesize': 16,    # title
#     'axes.labelsize': 15,     # x/y label
#     'legend.fontsize': 11,    # 图例
#     'xtick.labelsize': 14,    # x刻度
#     'ytick.labelsize': 14,    # y刻度
# })
# #
# plt.plot(bpp_sadn, psnr_sadn, '-o', color='black', linewidth=LineWidth, label='SADN')
# plt.plot(bpp_gacn, psnr_gacn, '-o', color='green', linewidth=LineWidth, label='GACN')
# plt.plot(bpp_bpg, psnr_bpg_SS_UIE, '-o', color='magenta', linewidth=LineWidth, label='BPG_SS-UIE')
# plt.plot(bpp_vvc, psnr_vvc_SS_UIE, '-o', color='#1E90FF', linewidth=LineWidth, label='VVC_SS-UIE')
# plt.plot(bpp_bpg, psnr_bpg_dcunet, '-o', color='coral', linewidth=LineWidth, label='BPG_DCUnet')
# plt.plot(bpp_vvc, psnr_vvc_dcunet, '-o', color='teal', linewidth=LineWidth, label='VVC_DCUNet')
# plt.plot(bpp_hevc ,psnr_hevc_SS_UIE, '-o', color='#BA55D3', linewidth=LineWidth, label='HEVC_SS-UIE')
# plt.plot(bpp_bpg, psnr_bpg_SMDR_IS, '-o', color='blue', linewidth=LineWidth, label='BPG_SMDR-IS')
# plt.plot(bpp_vvc, psnr_vvc_SMDR_IS, '-o', color='cyan', linewidth=LineWidth, label='VVC_SMDR-IS')
# plt.plot(bpp_hevc ,psnr_hevc_dcunet, '-o', color='gray', linewidth=LineWidth, label='HEVC_DCUNet')
# plt.plot(bpp_bpg, psnr_bpg_L3F, '-o', color='pink', linewidth=LineWidth, label='BPG_L3FMamba')
# plt.plot(bpp_vvc, psnr_vvc_L3F, '-o', color='brown', linewidth=LineWidth, label='VVC_L3FMamba')
# plt.plot(bpp_hevc ,psnr_hevc_SMDR_IS, '-o', color='#32CD32', linewidth=LineWidth, label='HEVC_SMDR-IS')
# plt.plot(bpp_hevc, psnr_hevc_L3F, '-o', color='orange', linewidth=LineWidth, label='HEVC_L3FMamba')
# plt.plot(bpp_UW, psnr_UW, '-o', color='red', linewidth=LineWidth+1, label='Ours')
# # #
# # # 添加图例和标签
# plt.legend(loc = (0.65, 0.01))
# plt.title('LFUB')
# plt.xlabel('Bitrate (bpp)')
# plt.ylabel('PSNR (dB)')
# plt.grid(True)
# # plt.savefig('psnr_bpp.png', dpi=300)
# plt.savefig('psnr_UW.png', dpi=300, bbox_inches='tight')  # 保存图像
# plt.show()


# SSIM

# ssim_bpg_L3F = np.array([0.494 ,0.551 ,0.568 ,0.600, 0.614, 0.627, 0.639 ])
# ssim_webp_L3F = np.array([0.336 ,0.343 ,0.373, 0.397 ,0.405, 0.416, 0.423 ])
# ssim_jpeg_L3F = np.array([0.197, 0.240 ,0.233 ,0.261 ,0.347, 0.379, 0.388 ])
# ssim_jpeg2000_L3F = np.array([0.317 ,0.326 ,0.333 ,0.341 ,0.355 ,0.358 ,0.362 ])
# ssim_hevc_L3F = np.array([0.517, 0.555 ,0.572, 0.606, 0.620, 0.634 ,0.645 ])
# ssim_vvc_L3F = np.array([0.546 ,0.583, 0.599, 0.630 ,0.643 ,0.655 ,0.666 ])
#
# ssim_bpg_dcunet = np.array([0.504, 0.562, 0.579, 0.613 ,0.629, 0.642, 0.654, ])
# ssim_webp_dcunet = np.array([0.339, 0.347, 0.381, 0.409 ,0.420 ,0.435 ,0.444 ])
# ssim_jpeg_dcunet = np.array([0.228, 0.263, 0.254, 0.284 ,0.362,0.395 ,0.472 ])
# ssim_jpeg2000_dcunet = np.array([0.325, 0.336 ,0.351 ,0.360 ,0.372 ,0.377 ,0.382 ])
# ssim_hevc_dcunet = np.array([0.530, 0.567 ,0.586, 0.618, 0.633, 0.646,0.658 ])
# ssim_vvc_dcunet = np.array([0.558, 0.594 ,0.610 ,0.640, 0.655,0.664 ,0.675 ])
#
#
#
# ssim_bpg_SS_UIE = np.array([0.458, 0.509, 0.526, 0.558, 0.573, 0.586, 0.599 ])
# ssim_webp_SS_UIE = np.array([0.314, 0.318, 0.333 ,0.349 ,0.355, 0.365,0.373])
# ssim_jpeg_SS_UIE = np.array([0.286, 0.289, 0.303, 0.307, 0.333, 0.353, 0.362 ])
# ssim_jpeg2000_SS_UIE = np.array([0.318, 0.328, 0.338, 0.347, 0.354, 0.357, 0.361 ])
# ssim_hevc_SS_UIE = np.array([0.488 ,0.522, 0.538, 0.571, 0.585, 0.599, 0.612 ])
# ssim_vvc_SS_UIE = np.array([0.496, 0.529, 0.543, 0.571, 0.584, 0.596, 0.607  ])
#
#
# ssim_bpg_SMDR_IS = np.array([0.479, 0.535, 0.553, 0.587, 0.603, 0.618, 0.631  ])
# ssim_webp_SMDR_IS = np.array([0.252, 0.253,0.263, 0.271 ,0.274, 0.278, 0.280 ])
# ssim_jpeg_SMDR_IS = np.array([0.229 ,0.234 ,0.240, 0.243, 0.248, 0.254, 0.259  ])
# ssim_jpeg2000_SMDR_IS = np.array([0.239, 0.240,0.243, 0.245, 0.247 ,0.249 ,0.251 ])
# ssim_hevc_SMDR_IS = np.array([0.507, 0.543, 0.561, 0.595, 0.610,0.625, 0.638])
# ssim_vvc_SMDR_IS = np.array([0.526, 0.562, 0.579, 0.610, 0.624 ,0.638, 0.650])
#
# ssim_sadn = np.array([0.763,0.768, 0.774, 0.781, 0.785, 0.787, 0.789])
# ssim_gacn = np.array([0.723,0.735, 0.748 ,0.752 ,0.764,0.762,0.764  ])
# ssim_UW = np.array([ 0.764 ,0.770, 0.777, 0.783, 0.787,0.79,0.794])

# 设置图形的线宽
# LineWidth = 1.5
#
# plt.plot(bpp_sadn,  -10 * np.log10(np.subtract(1,ssim_sadn)), '-o', color='black', linewidth=LineWidth, label='SADN')
# plt.plot(bpp_gacn,  -10 * np.log10(np.subtract(1,ssim_gacn)), '-o', color='green', linewidth=LineWidth, label='GACN')
# plt.plot(bpp_bpg, -10 * np.log10(np.subtract(1,ssim_bpg_SS_UIE)), '-o', color='magenta', linewidth=LineWidth, label='BPG_SS-UIE')
# plt.plot(bpp_vvc, -10 * np.log10(np.subtract(1,ssim_vvc_SS_UIE)), '-o', color='#1E90FF', linewidth=LineWidth, label='VVC_SS-UIE')
# plt.plot(bpp_bpg,  -10 * np.log10(np.subtract(1,ssim_bpg_dcunet)), '-o', color='coral', linewidth=LineWidth, label='BPG_DCUNet')
# plt.plot(bpp_vvc,  -10 * np.log10(np.subtract(1,ssim_vvc_dcunet)), '-o', color='teal', linewidth=LineWidth, label='VVC_DCUNet')
# plt.plot(bpp_hevc ,-10 * np.log10(np.subtract(1,ssim_hevc_SS_UIE)), '-o', color='#BA55D3', linewidth=LineWidth, label='HEVC_SS-UIE')
# plt.plot(bpp_bpg, -10 * np.log10(np.subtract(1,ssim_bpg_SMDR_IS)), '-o', color='blue', linewidth=LineWidth, label='BPG_SMDR-IS')
# plt.plot(bpp_vvc, -10 * np.log10(np.subtract(1,ssim_vvc_SMDR_IS)), '-o', color='cyan', linewidth=LineWidth, label='VVC_SMDR-IS')
# plt.plot(bpp_hevc,  -10 * np.log10(np.subtract(1,ssim_hevc_dcunet)), '-o', color='gray', linewidth=LineWidth, label='HEVC_DCUNet')
# plt.plot(bpp_bpg,  -10 * np.log10(np.subtract(1,ssim_bpg_L3F)), '-o', color='pink', linewidth=LineWidth, label='BPG_L3FMamba')
# plt.plot(bpp_vvc,  -10 * np.log10(np.subtract(1,ssim_vvc_L3F)), '-o', color='brown', linewidth=LineWidth, label='VVC_L3FMamba')
# plt.plot(bpp_hevc ,-10 * np.log10(np.subtract(1,ssim_hevc_SMDR_IS)), '-o', color='#32CD32', linewidth=LineWidth, label='HEVC_SMDR-IS')
# plt.plot(bpp_hevc,  -10 * np.log10(np.subtract(1,ssim_hevc_L3F)), '-o', color='orange', linewidth=LineWidth, label='HEVC_L3FMamba')
#
# plt.plot(bpp_UW,  -10 * np.log10(np.subtract(1,ssim_UW)), '-o', color='red', linewidth=LineWidth+1, label='Ours')
# #
# # 添加图例和标签
# plt.legend(loc = (0.65, 0.01))
# plt.title('LFUB')
# plt.xlabel('Bitrate (bpp))')
# plt.ylabel('SSIM (dB)')
# plt.grid(True)
# plt.savefig('ssim_UW.png', dpi=300, bbox_inches='tight')  # 保存图像
# # 显示图形
# plt.show()

# # 计算结果
# print('BD-rate (bpg_L3F):', BD_RATE(bpp_bpg, psnr_bpg_L3F, bpp_gacn, psnr_gacn))    #好的——差的
# print('BD-rate (webp_L3F):', BD_RATE(bpp_webp, psnr_webp_L3F, bpp_gacn, psnr_gacn))
# print('BD-rate (jpeg_L3F):', BD_RATE(bpp_jpeg, psnr_jpeg_L3F, bpp_gacn, psnr_gacn))
# print('BD-rate (jpeg2k_L3F):', BD_RATE(bpp_jpeg2000, psnr_jpeg2000_L3F, bpp_gacn, psnr_gacn))
# print('BD-rate (hevc_L3F):', BD_RATE(bpp_hevc, psnr_hevc_L3F, bpp_gacn, psnr_gacn))
# print('BD-rate (vvc_L3F):', BD_RATE(bpp_vvc, psnr_vvc_L3F, bpp_gacn, psnr_gacn))
# print('BD-rate (bpg_dcunet):', BD_RATE(bpp_bpg, psnr_bpg_dcunet, bpp_gacn, psnr_gacn))
# print('BD-rate (webp_dcunet):', BD_RATE( bpp_webp,psnr_webp_dcunet, bpp_gacn, psnr_gacn))
# print('BD-rate (jpeg_dcunet):', BD_RATE( bpp_jpeg,psnr_jpeg_dcunet, bpp_gacn, psnr_gacn))
# print('BD-rate (jpeg2k_dcunet):', BD_RATE(bpp_jpeg2000, psnr_jpeg2000_dcunet, bpp_gacn, psnr_gacn))
# print('BD-rate (hevc_dcunet):', BD_RATE(bpp_hevc, psnr_hevc_dcunet, bpp_gacn, psnr_gacn))
# print('BD-rate (vvc_dcunet):', BD_RATE(bpp_vvc, psnr_vvc_dcunet, bpp_gacn, psnr_gacn))
# print('BD-rate (sadn-gacn):', BD_RATE( bpp_sadn, psnr_sadn, bpp_gacn, psnr_gacn))
print('BD-rate (sadn-gacn):', BD_RATE( bpp_sadn, psnr_sadn, bpp_gacn, psnr_gacn))
print('BD-rate (ours-gacn):', BD_RATE(bpp_UW, psnr_UW, bpp_gacn, psnr_gacn),'\n')

print('BD-PSNR (bpg_L3F):', BD_PSNR( bpp_bpg, psnr_bpg_L3F,bpp_gacn, psnr_gacn))    #好的——差的
print('BD-PSNR (webp_L3F):', BD_PSNR(bpp_webp, psnr_webp_L3F,bpp_gacn, psnr_gacn,))
print('BD-PSNR (jpeg_L3F):', BD_PSNR(bpp_jpeg, psnr_jpeg_L3F,bpp_gacn, psnr_gacn,))
print('BD-PSNR (jpeg2k_L3F):', BD_PSNR(bpp_jpeg2000, psnr_jpeg2000_L3F,bpp_gacn, psnr_gacn,))
print('BD-PSNR (hevc_L3F):', BD_PSNR(bpp_hevc, psnr_hevc_L3F,bpp_gacn, psnr_gacn,))
print('BD-PSNR (vvc_L3F):', BD_PSNR(bpp_vvc, psnr_vvc_L3F,bpp_gacn, psnr_gacn,))
print('BD-PSNR (bpg_dcunet):', BD_PSNR(bpp_bpg, psnr_bpg_dcunet,bpp_gacn, psnr_gacn,))
print('BD-PSNR (webp_dcunet):', BD_PSNR(bpp_webp, psnr_webp_dcunet,bpp_gacn, psnr_gacn,))
print('BD-PSNR (jpeg_dcunet):', BD_PSNR(bpp_jpeg, psnr_jpeg_dcunet,bpp_gacn, psnr_gacn,))
print('BD-PSNR (jpeg2k_dcunet):', BD_PSNR(bpp_jpeg2000, psnr_jpeg2000_dcunet,bpp_gacn, psnr_gacn,))
print('BD-PSNR (hevc_dcunet):', BD_PSNR(bpp_hevc, psnr_hevc_dcunet,bpp_gacn, psnr_gacn,))
print('BD-PSNR (vvc_dcunet):', BD_PSNR(bpp_vvc, psnr_vvc_dcunet,bpp_gacn, psnr_gacn,))
print('----------------------------------------------------------------------------------')
print('BD-PSNR (bpg_SS_UIE):', BD_PSNR(bpp_bpg, psnr_bpg_SS_UIE,bpp_gacn, psnr_gacn,))    #好的——差的
print('BD-PSNR (webp_SS_UIE):', BD_PSNR(bpp_webp, psnr_webp_SS_UIE,bpp_gacn, psnr_gacn,))
print('BD-PSNR (jpeg_SS_UIE):', BD_PSNR(bpp_jpeg, psnr_jpeg_SS_UIE,bpp_gacn, psnr_gacn,))
print('BD-PSNR (jpeg2k_SS_UIE):', BD_PSNR(bpp_jpeg2000, psnr_jpeg2000_SS_UIE,bpp_gacn, psnr_gacn,))
print('BD-PSNR (hevc_SS_UIE):', BD_PSNR(bpp_hevc, psnr_hevc_SS_UIE,bpp_gacn, psnr_gacn))
print('BD-PSNR (vvc_SS_UIE):', BD_PSNR(bpp_vvc,psnr_vvc_SS_UIE,bpp_gacn, psnr_gacn))
print('BD-PSNR (bpg_SMDR_IS):', BD_PSNR(bpp_bpg, psnr_bpg_SMDR_IS,bpp_gacn, psnr_gacn))
print('BD-PSNR (webp_SMDR_IS):', BD_PSNR(bpp_webp, psnr_webp_SMDR_IS,bpp_gacn, psnr_gacn))
print('BD-PSNR (jpeg_SMDR_IS):', BD_PSNR(bpp_jpeg, psnr_jpeg_SMDR_IS,bpp_gacn, psnr_gacn))
print('BD-PSNR (jpeg2k_SMDR_IS):', BD_PSNR(bpp_jpeg2000, psnr_jpeg2000_SMDR_IS,bpp_gacn, psnr_gacn))
print('BD-PSNR (hevc_SMDR_IS):', BD_PSNR(bpp_hevc, psnr_hevc_SMDR_IS,bpp_gacn, psnr_gacn))
print('BD-PSNR (vvc_SMDR_IS):', BD_PSNR(bpp_vvc, psnr_vvc_SMDR_IS,bpp_gacn, psnr_gacn))

print('BD-PSNR (sadn):', BD_PSNR(bpp_sadn, psnr_sadn,bpp_gacn, psnr_gacn))
print('BD-PSNR (our):', BD_PSNR(bpp_UW, psnr_UW,bpp_gacn, psnr_gacn))
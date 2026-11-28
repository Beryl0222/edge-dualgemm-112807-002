# 同一份稀疏整数量化权重的双向 GEMM

权重形状 N=9、K=11，矩阵逻辑含义为 W[N,K]，两方向的激活矩阵分别为 B×K 与 B×N，样本激活为整数实值。packed_rows 是每行独立的无符号四位码流，字节低半先读，尾半字节无效，可非零。mask 为 0 缺失、1 占据。group_k 沿 K 给出闭开分组与零点 z、尺度 s，解码值是 (码−z)×s。calibration 的行、列分组是板侧校准样本的观测分带，三元组末项是分带编号。板卡的毛误差是与未量化导入权重的最大绝对误差，board row_tile 和 col_tile 是实际物理块粒度。outliers 的 row,col 从零起算，值替代码解出的单元。板端校验使用 SHA-256 十六进制串。 sources 依次指权重页、稀疏位和同一批未压缩导出数组。独立宽行用 x_wide、wide_packed 和 wide_mask 表示，每行半字节解释不变。  outlier 坐标在提交前须有占据位。同一制品各方向的校准比较使用该方向列出的 x_class 或 x_recon，heldout 是额外请求。

samples/capture.json 记录离线合成采集的布局、参数和到达顺序。其 tensors 字段列出了可读张量，张量文件按形状保存数值和负载摘要。

运行使用 Python 3.11 和 requirements.txt 锁定的 NumPy。若使用新环境，可先安装依赖。

```sh
python3 -m pip install -r requirements.txt
python3 -m materials
python3 -m unittest discover -s tests -v
```

materials 可读取这些输入，打印张量类型、维度、字节数。测试检查同一批样本的协议约定。

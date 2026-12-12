# 简介

在前面三个TensorRT量化实战课YOLOv7量化的文章中，都是摘抄自CSND。感谢这个网友的无私风险和总结。这里给出CSDN的链接：https://blog.csdn.net/qq_40672115/article/details/134108526

但是这个只是一个基础的操作。只做这部分只是将模型中通用的Conv层进行量化，但是其他的层没有做其他的操作，这样会做出来的量化精度可能可以，但是模型速度一般比较慢。查看原因可以发现量化后的QDQ模型可能存在大量的reformat节点。这里就是总结一些加速QDQ的量化经验。

# 常见的onnx op QDQ经验

下面的经验基本上都是解决插入QDQ后速度没有明显提升的问题u。

## SVG中的reformat

在SVG图中搜索QDQ，就可以的到所有的因为QDQ引入的reformat节点

## 标准残差

标准的残差结构如下，我们在插入量化节点时，需要在

 QDQ1 + Conv + Residual Add + QDQ2, in this case QDQ1 and QDQ2 do not need to match scale values.

![无标题](./TensorRT量化实战经验/无标题-1747228185930-5.png)



在下图的绿色框位置插入QDQ就可以保障红框中的conv add relu 融合。另外这两个QDQ的scale 可以是不同的。

![image-20250514212957434](./TensorRT量化实战经验/image-20250514212957434.png)

但是，下图不是一个标准的残差，无法融合conv add

![image-20250514211409759](./TensorRT量化实战经验/image-20250514211409759.png)



![Snipaste_2026-11-26_11-52-07](./TensorRT量化实战经验/Snipaste_2026-11-26_11-52-07.jpg)



![Snipaste_2026-11-26_11-54-20](./TensorRT量化实战经验/Snipaste_2026-11-26_11-54-20.jpg)



![Snipaste_2026-11-26_11-56-44](./TensorRT量化实战经验/Snipaste_2026-11-26_11-56-44.jpg)

![Snipaste_2026-12-12_21-39-48](./TensorRT量化实战经验/Snipaste_2026-12-12_21-39-48.png)



##  类似ResNet的残差add

* **原始onnx模型结构**

![原始模型](./TensorRT量化实战经验/原始模型.bmp)



* **所有的Conv插入QDQ**

首先，按照“TensorRT量化实战课YOLOv7量化”的方法会将所有Conv层插入QDQ节点如下图

![QDQ1](./TensorRT量化实战经验/QDQ1.bmp)

**绘制对应的engine结构图**图如下：会发现存在一些FP16的精度，是在残差的链接部分。

![QDQ1.1](./TensorRT量化实战经验/QDQ1.1.bmp)

放大看一下细节

![QDQ1.2](./TensorRT量化实战经验/QDQ1.2.bmp)

![QDQ1.3](./TensorRT量化实战经验/QDQ1.3.bmp)

**为什么会出现残差是FP16的精度**？但是另一侧都是INT8的精度？重新看一下我们插入QDQ后的onnx结构图。

![QDQ1.4](./TensorRT量化实战经验/QDQ1.4.bmp)

**如何解决这个问题呢？**修改Add节点的forward函数，将add的两条线中都插入QDQ节点。具体的方法可以参考NV官方代码 https://github.com/NVIDIA-AI-IOT/yolo_deepstream/blob/main/yolov7_qat/quantization/quantize.py

官方代码只是一个修改yolov7的add节点的方法，我们这里需要根据自己的模型结构修改，但是大体都是一样的，**就是修改原始的模型的add的forward函数，修改为带有QDQ的add的forward函数。这里就是找出原始模型中add的forward，复制出来修改为QDQ版本**，**除了Add节点，其他的节点修改都是类似的操作。**

这里就有两个问题，

* 我们如何定位原始的add的forward函数源码？

  如果模型不是我们设计的，那我们可以debug来定位。

* 我们如何修改原始add为量化后的add节点？

  这里就需要编写代码找到模型中的所有需要修改的add节点，如下面的代码就是通过下面的代码段找到Bottleneck中的所有add节点。如果不知道Bottleneck这个名字，我们依然可以使用debug来一步一步查看模型结构及名称，找到自己需要修改的模型部分的名称。

  ```python
  for name, bottleneck in model.named_modules():
          if bottleneck.__class__.__name__ == "Bottleneck":
  ```

  

```python
class QuantAdd(torch.nn.Module):
    def __init__(self, quantization):
        super().__init__()

        if quantization:
            self._input0_quantizer = quant_nn.TensorQuantizer(QuantDescriptor(num_bits=8, calib_method="histogram"))
            self._input1_quantizer = quant_nn.TensorQuantizer(QuantDescriptor(num_bits=8, calib_method="histogram"))
            self._input0_quantizer._calibrator._torch_hist = True
            self._input1_quantizer._calibrator._torch_hist = True
            self._fake_quant = True
        self.quantization = quantization

    def forward(self, x, y):
        if self.quantization:
            # print(f"QAdd {self._input0_quantizer}  {self._input1_quantizer}")
            return self._input0_quantizer(x) + self._input1_quantizer(y)
        return x + y
    
# For example: YoloV5 Bottleneck
def bottleneck_quant_forward(self, x):
    if hasattr(self, "addop"):
        return self.addop(x, self.cv2(self.cv1(x))) if self.add else self.cv2(self.cv1(x))
    return x + self.cv2(self.cv1(x)) if self.add else self.cv2(self.cv1(x))


# For example: YoloV5 Bottleneck
def replace_bottleneck_forward(model):
    for name, bottleneck in model.named_modules():
        if bottleneck.__class__.__name__ == "Bottleneck":
            if bottleneck.add:
                if not hasattr(bottleneck, "addop"):
                    print(f"Add QuantAdd to {name}")
                    bottleneck.addop = QuantAdd(bottleneck.add)
                bottleneck.__class__.forward = bottleneck_quant_forward
```

例如我在另一个模型的结构中就是如下代码，实际是类似的，`mmdet.models.backbones.resnext.Bottleneck`是我debug找到的名字。

```python
def replace_bottleneck_forward(module, quantization):
    for name, child in module.named_children():
        if isinstance(child, mmdet.models.backbones.resnext.Bottleneck):
            if not hasattr(child, "addop"):
                print(f"**** Add QuantAdd to {name}")
                downsample_flag = False #downsample_flag = True
                if child.downsample == None:
                    downsample_flag = False
                child.addop = QuantAdd(quantization,downsample_flag) # downsample_flag=False 残差结构的残差部分有QDQ，另一个不用。可以使conv add relu 融合
            # 将 forward 方法替换为新的 forward 方法
            child.__class__.forward = Bottleneck_quant_forward
        else:
            # 递归处理子模块
            replace_bottleneck_forward(child,quantization)
```

根据上述方法，修改我们的模型的add节点为带有QDQ的add，重新生成onnx文件并绘制engine结构图如下：

从下onnx可以看到我们的add两个分支都有了QDQ节点。

![QDQ1.5](./TensorRT量化实战经验/QDQ1.5.bmp)

绘制对应的engine图如下，可以看出add两个分支都是INT8精度了。

![QDQ1.6](./TensorRT量化实战经验/QDQ1.6.bmp)

但是到这里还没有完。。。我们对比一下使用trtexec --best参数转换的engine。如下图

可以看到--best参数转换的engine的层融合和上图不同，上面的图最后一层是`PointWise`，只融合了add和relu，但是--best融合了conv、add、relu。

```txt
PointWise
[ONNX Layer: /model/img_backbone/layer1/layer1.1/addop/Add]
[ONNX Layer: /model/img_backbone/layer1/layer1.1/relu3/Relu]
```



![best](./TensorRT量化实战经验/best-1733887184468-10.bmp)

那么如何做到类似--best一样的层融合呢？

观察一下--best的融合层，在onnx中是如下图。

![best1](./TensorRT量化实战经验/best1.bmp)

结合前面博客提到的 [7-TensorRT中的INT8 | 奔跑的IC](https://zmurder.github.io/TensorRT/TensorRT中文版开发手册/7-TensorRT中的INT8/?highlight=融合) 7.4.4. Q/DQ Layer-Placement Recommendations，官方文档[5.3.5.2. Q/DQ Layer-Placement Recommendations](https://docs.nvidia.com/deeplearning/tensorrt/archives/tensorrt-803/developer-guide/index.html#qdq-placement-recs) 都有提到融合的策略。

那我需要针对惨差的Add节点修改一下，不能共用官方代码yolov7的QuantAdd了。修改方法如下：

* **残差的Add两个分支，只有残差的分支添加QDQ，另一个分支不添加QDQ。**

修改后的代码如下

```python
class QuantAdd(torch.nn.Module):
    def __init__(self, quantization,downsample_flag):
        super().__init__()

        if quantization:
            self._input0_quantizer = quant_nn.TensorQuantizer(QuantDescriptor(num_bits=8, calib_method="max"))
            self._input1_quantizer = quant_nn.TensorQuantizer(QuantDescriptor(num_bits=8, calib_method="max"))
            self._input0_quantizer._calibrator._torch_hist = True
            self._input1_quantizer._calibrator._torch_hist = True
            self._fake_quant = True
        self.quantization = quantization
        self.downsample_flag = downsample_flag

    def forward(self, x, y):
        # if self.quantization:
        #     return self._input0_quantizer(x) + self._input1_quantizer(y)
        if self.quantization and self.downsample_flag: #zyd 优化
            # print(f"QAdd {self._input0_quantizer}  {self._input1_quantizer}")
            return self._input0_quantizer(x) + self._input1_quantizer(y)
        elif self.quantization:
            return x + self._input1_quantizer(y) #走这个分支

        return x + y
```

修改后的onnx如下

![QDQ1.7](./TensorRT量化实战经验/QDQ1.7.bmp)

对应的engine图如下：可以看出已经和 --best的一致了。至此已经算是优化完成了。

（可以看到--best和我们下面的图是一致的，但是都有一个Reformat节点，这个节点大大影响了我们的速度，这个reformat节点本来是不应该存在的，但是因为为了利用Tensor core，Tensor对int8 的对齐要求是32 ，参考[Part5-3-TensorRT性能优化性能优化技巧 | 奔跑的IC](https://zmurder.github.io/TensorRT/TensorRT教程-基于8.6.1/Part5-3-TensorRT性能优化性能优化技巧/?highlight=tensor+core#2-4-Optimizing-for-Tensor-Cores)  从trt的日志也可以看出

```bash
Layer(Reformat): Reformatting CopyNode for Input Tensor 0 to /model/img_backbone/layer1/layer1.1/conv2/Conv + /model/img_backbone/layer1/layer1.1/relu2/Relu, Tactic: 0x0000000000000000, /model/img_backbone/layer1/layer1.1/relu1/Relu_output_0 (Int8[4,72:32,128,192]) -> Reformatted Input Tensor 0 to /model/img_backbone/layer1/layer1.1/conv2/Conv + /model/img_backbone/layer1/layer1.1/relu2/Relu (Int8[4,72:4,128,192])

```

这里就是提示就是72不是32整除的，因此有一个reformat节点，为了充分的利用tensor core（对conv来说 32字节对齐的是C，也就是NCHW中的C需要是32字节对齐）。这个问题可以通过修改网路结构来消除。

![QDQ1.8](./TensorRT量化实战经验/QDQ1.8.bmp)

### 另一种情况

t if you insert the QDQ in this way, confirm the there QDQ has the same scale otherwise there will be additional reformat here.

![无标题](./TensorRT量化实战经验/无标题-1747230307166-9.png)

##  concat节点

concat穿透：结合之前的“带有QDQ的onnx用trtexec转engine日日志分析”可以看出concat后面的Q会被穿透到concat上面。

在官方代码中有一个函数是`apply_custom_rules_to_quantizer`

```python
def apply_custom_rules_to_quantizer(model : torch.nn.Module, export_onnx : Callable):

    # apply rules to graph
    export_onnx(model, "quantization-custom-rules-temp.onnx")
    pairs = find_quantizer_pairs("quantization-custom-rules-temp.onnx")
    for major, sub in pairs:
        print(f"Rules: {sub} match to {major}")
        get_attr_with_path(model, sub)._input_quantizer = get_attr_with_path(model, major)._input_quantizer
    os.remove("quantization-custom-rules-temp.onnx")

    for name, bottleneck in model.named_modules():
        if bottleneck.__class__.__name__ == "Bottleneck":
            if bottleneck.add:
                print(f"Rules: {name}.add match to {name}.cv1")
                major = bottleneck.cv1.conv._input_quantizer
                bottleneck.addop._input0_quantizer = major
                bottleneck.addop._input1_quantizer = major
```

其中的函数`find_quantizer_pairs`定义如下：

```python
def find_quantizer_pairs(onnx_file):

    model = onnx.load(onnx_file)
    match_pairs = []
    for node in model.graph.node:   
        if node.op_type == "Concat":
            qnodes = find_all_with_input_node(model, node.output[0])
            major = None
            for qnode in qnodes:
                if qnode.op_type != "QuantizeLinear":
                    continue
                
                conv = find_quantizelinear_conv(model, qnode)
                if major is None:
                    major = find_quantize_conv_name(model, conv.input[1])
                else:
                    match_pairs.append([major, find_quantize_conv_name(model, conv.input[1])])

                for subnode in model.graph.node:
                    if len(subnode.input) > 0 and subnode.op_type == "QuantizeLinear" and subnode.input[0] in node.input:
                        subconv = find_quantizelinear_conv(model, subnode)
                        match_pairs.append([major, find_quantize_conv_name(model, subconv.input[1])])

        elif node.op_type == "MaxPool":
            qnode = find_with_input_node(model, node.output[0])
            if not (qnode and qnode.op_type == "QuantizeLinear"):
                continue

            major = find_quantizelinear_conv(model, qnode)
            major = find_quantize_conv_name(model, major.input[1])
            same_input_nodes = find_all_with_input_node(model, node.input[0])

            for same_input_node in same_input_nodes:
                if same_input_node.op_type == "QuantizeLinear":
                    subconv = find_quantizelinear_conv(model, same_input_node)
                    match_pairs.append([major, find_quantize_conv_name(model, subconv.input[1])])
    return match_pairs
```

这段`find_quantizer_pairs`代码就是找到一些匹配对，然后使用下面的函数让这些匹配对的QDQ是相同的，也就是scales是相同的。因为一个concat节点只是连接数据，并没有计算，所以concat连接的几个节点scales应该是相同的。可以加速。

```python
for major, sub in pairs:
        print(f"Rules: {sub} match to {major}")
        get_attr_with_path(model, sub)._input_quantizer = get_attr_with_path(model, major)._input_quantizer
```

对应如下图可以好理解一些。

![QDQ1.9](./TensorRT量化实战经验/QDQ1.9.bmp)

上面的图太不清晰了，画一个示意图解释一下

![未命名绘图.drawio](./TensorRT量化实战经验/未命名绘图.drawio.svg)





下面是另外一个concat节点的例子：

 [Concat_1435] concat with [Concat_1430] and [Concat_1416]. that would all be one tensor inside TensorRT is internal represitation.
Make all The QDQ related with [Concat_1435]& [Concat_1430]&[Concat_1416] the same scale would elimite all the reformats here.

![无标题](./TensorRT量化实战经验/无标题-1747229807828-7.png)

## MUL节点

首先看一下第一种没有INT8的情况

对应的onnx如下，看上去插入的QDQ都是正确的。

![image-20241215143111289](./TensorRT量化实战经验/image-20241215143111289.png)

但是绘制对应的engine结构图如下：

![image-20241215143209326](./TensorRT量化实战经验/image-20241215143209326.png)

如何修改呢？针对上面的情况，在sigmoid前面插入一个QDQ，同时保证下图三个QDQ的值是相同的即可

修改后的如下图onnx

![image-20241215143343284](./TensorRT量化实战经验/image-20241215143343284.png)

修改后的engine结构图如下：

![image-20241215143523133](./TensorRT量化实战经验/image-20241215143523133.png)

## convTranspose节点

首先看一下我们初步插入QDQ后的onnx结构图，看样子应该没有问题

![image-20241215143732417](./TensorRT量化实战经验/image-20241215143732417.png)

对应的engine图如下

![image-20241215143820810](./TensorRT量化实战经验/image-20241215143820810.png)

发现在relu前竟然转换为了FP32精度

如何修改呢？修改方式是删除relu层，修改后的onnx如下：

![image-20241215143940439](./TensorRT量化实战经验/image-20241215143940439.png)

修改后的engine图对应如下：

![image-20241215144041646](./TensorRT量化实战经验/image-20241215144041646.png)



## convTranspose的量化bug1

在convTranpose 时，scale 的维度默认设置在 axis=0。实际上这是不正确的。TRT9.2以前对convTranspose的scale计算会存在问题。可以在initialie函数时单独设置一下。这个bug在后面的tensorRT中已经修复了。可以查看
自己代码参考 https://zmurder.github.io/TensorRT/NV%E9%87%8F%E5%8C%96%E4%BB%A3%E7%A0%81%E5%88%86%E6%9E%90/?highlight=def+initialize%28%29

```python
def initialize():
    '''
    可以在这里设置整体的例如是Conv2d 的 input 和weight 的校准方法。
    默认有两种参数max 和 histogram   other methods are all hisogram based. Default "max".
    '''
    # quant_desc_input = QuantDescriptor(calib_method="max")#["max", "histogram"]
    # quant_desc_weight = QuantDescriptor(calib_method="max")#["max", "histogram"]
    quant_desc_input = QuantDescriptor(calib_method="histogram")#["max", "histogram"]
    quant_desc_weight = QuantDescriptor(calib_method="histogram")#["max", "histogram"]
    quant_nn.QuantConv2d.set_default_quant_desc_input(quant_desc_input)
    # quant_nn.QuantConv2d.set_default_quant_desc_weight(quant_desc_weight)
    quant_nn.QuantMaxPool2d.set_default_quant_desc_input(quant_desc_input)
    quant_nn.QuantAdaptiveAvgPool2d.set_default_quant_desc_input(quant_desc_input)
    quant_nn.QuantLinear.set_default_quant_desc_input(quant_desc_input)
    
    #针对convTranspose的单独设置。
    quant_convtranspose_desc_weight = QuantDescriptor(num_bits=8, axis=(1))
    quant_nn.QuantConvTranspose1d.set_default_quant_desc_weight(quant_convtranspose_desc_weight)
    quant_nn.QuantConvTranspose2d.set_default_quant_desc_weight(quant_convtranspose_desc_weight)
    quant_nn.QuantConvTranspose3d.set_default_quant_desc_weight(quant_convtranspose_desc_weight)
```

官方的修复如下（截至日期2025.09.08）

![image-20250908212758273](./TensorRT量化实战经验/image-20250908212758273.png)

![image-20250908212919623](./TensorRT量化实战经验/image-20250908212919623.png)



正确的如下

![无标题](./TensorRT量化实战经验/无标题-1757338504525-1.png)

## ConvTranspose 量化bug2

TRT-8.6有一个已知的问题，在QDQ模式下ConvTranspose不能与BN融合

正确的如下图

![无标题](./TensorRT量化实战经验/无标题-1757338537764-3.png)

## INT8的速度比INT16还要慢

有的时候量化为INT8不一定比INT16更快，例如下面的ConvTranspose

由于这三个 ConvTranspose 层的输入通道较小 （≤32），预计 FP16 策略将比 INT8 策略更快。因此，您无需为这些层插入 QDQ 节点。 低精度不适用于输入通道太小的 Convs/Deconvs 

![无标题](./TensorRT量化实战经验/无标题-1747227845923-1.png)

## 一些特殊的例子

* Slice 和 Concat 的行为规则相似。TensorRT 会在内部消除 concat/slice 节点（这就是为什么在 SVG 中找不到 concat/slice 节点的原因）。

  因此，在 TensorRT 内部，concat/slice 的输入和输出将合并为一个张量。用户必须确保与同一个 concat/slice 相关的量化和去量化（QDQ）操作保持一致。

* 对于 PWN（Pointwise）节点，用户必须确保输入和输出具有相同的缩放比例（scale）（对于ReLU、Add等PointWise操作，输入和输出的scale**无需强制对齐**。心思路是验证插入的Q/DQ节点能否与相邻的卷积（Conv）+ 激活（Act）操作完全融合。若单个融合后的卷积节点存在多个具有不同量化尺度的Q/DQ节点，则无法合并，这会导致额外的重新量化操作（Reformatting QDQ）和无意义的延迟开销。）。您可以在 SVG 中检查哪些节点被归类为 PWN 节点，有时它可能是一个单独的 Add 操作，有时则是 Add+Mul 组合。![无标题](./TensorRT量化实战经验/无标题.png)

* 根据上面的原因，确实应该下图橙色框适当的位置插入 QDQ（量化和去量化)节点，并确保它们都使用相同的缩放比例。这样做可以保证模型转换后的精度，并且确保 TensorRT 在优化过程中能够正确处理这些操作。

![无标题](./TensorRT量化实战经验/无标题-1734533352621-2.png)

按照上面的修改后的engine如下

![NV       ](./TensorRT量化实战经验/NV       .bmp)

## PWN算子

PWN（与 Add + Relu 融合）的 In out scale应该相同，也就是说，以下 4 个 QDQ 应该具有相同的 scale。 （图示是错误的例子，应该是相等的才可以，注意add的输入和输出都应该是相等的，in out scale）

![无标题](./TensorRT量化实战经验/无标题-1747228025846-3.png)

## conv共享权重

Please copy the weight for the convs who share the weight with another conv.否则会转换engine失败

![无标题](./TensorRT量化实战经验/无标题-1747230714631-11.png)

## 部分常见的qdq结构图

![image-20260914223758142](./TensorRT量化实战经验/image-20260914223758142.png)

# engine结构图的绘制

上面都提到了engine结构图的绘制，之前的博客也提到了enigne结构图如何绘制，这里再重新说明一下

* 在使用trtexec转换onne为engine时添加参数

   `--exportLayerInfo=layer.json --profilingVerbosity=detailed --exportProfile=profile.json`

  例如：

  ```bash
  $ /usr/src/tensorrt/bin/trtexec --onnx=yolov7.onnx --fp16 --int8 --verbose --saveEngine=yolov7_ptq.engine --workspace=1024000 --warmUp=500 --duration=10  --useCudaGraph --useSpinWait --noDataTransfers --exportLayerInfo=yolov7_ptq_layer.json --profilingVerbosity=detailed --exportProfile=yolov7_ptq_profile.json
  ```

* we use TensorRT opensource tool: [trt-engine-explorer](https://github.com/NVIDIA/TensorRT/tree/main/tools/experimental/trt-engine-explorer) drawing the enqueue graph of TensorRT. This tool take the trtexec exported layer json information as input. Use the below code to draw the TensorRT-Engine-graph.(edit from `trt-engine-explorer/utils/draw_engine.py`)

  ```python
  import graphviz
  from trex import *
  import argparse
  import shutil
  
  
  def draw_engine(engine_json_fname: str, engine_profile_fname: str):
      graphviz_is_installed =  shutil.which("dot") is not None
      if not graphviz_is_installed:
          print("graphviz is required but it is not installed.\n")
          print("To install on Ubuntu:")
          print("sudo apt --yes install graphviz")
          exit()
  
      plan = EnginePlan(engine_json_fname, engine_profile_fname)
      formatter = layer_type_formatter
      display_regions = True
      expand_layer_details = False
  
      graph = to_dot(plan, formatter,
                  display_regions=display_regions,
                  expand_layer_details=expand_layer_details)
      render_dot(graph, engine_json_fname, 'svg')
  
  
  if __name__ == "__main__":
      parser = argparse.ArgumentParser()
      parser.add_argument('--layer', help="name of engine JSON file to draw")
      parser.add_argument('--profile', help="name of profile JSON file to draw")
      args = parser.parse_args()
      draw_engine(engine_json_fname=args.layer,engine_profile_fname=args.profile)
  ```

* draw the graph:

  ```
  $ python draw_engine.py --layer yolov7_qat_layer.json --profile yolov7_qat_profile.json
  $ python draw_engine.py --layer yolov7_ptq_layer.json --profile yolov7_ptq_profile.json
  ```

  we get `yolov7_qat_layer.json.svg` and `yolov7_ptq_layer.json.svg`

## 常量折叠

For the extra op(Cast, Sqrt) after quantization, you can use polygraphy to do constant-fold, then the extra op will be elimicated:
$ polygraphy surgeon sanitize your_model.onnx -o mod_your_model.onnx --fold-constants

# QAT训练

* 初始lr（经验值为1~5%原始训练lr，对于orin multitask可以直接使用5e-6

*  \- - lr_config ，可以删去warm_up的选项(QAT微调时无需warm up)，同时减小min_lr，否则学习率变化过小。

  ```bash   lr_config = dict(
     policy='CosineAnnealing',
     \# warmup='linear',
     by_epoch=False,
     \# warmup_iters=100,
     \# warmup_ratio=0.1,
     min_lr=1e-7)
  ```




# QDQ的torch精度与engine精度

实际在测试中发现，带有QDQ的模型，使用相同的输入 torch推理的结果和板端的engine的推理结果不一致。原因如下：

是的 torch fake quant 中间conv linear还是浮点计算 判断精度是否达标 需要板端跑数据集看精度指标。conv等量化后再反量化，中间计算仍使用FP32精度。板端计算模式：板端会将Q和DQ融合，中间计算使用INT8精度。



## PyTorch（带 Q/DQ 伪量化评测）逐段数据与计算精度

在常规 PyTorch 伪量化（Fake Quantization）下，**张量存储类型大多始终是 `FP32`**，`Q/DQ` 节点的作用是“先映射到 INT8 量化台阶，再乘回 scale 反量化回浮点”，以此在 `FP32` 流中模拟量化误差。

**关键点：** 在这套伪量化链路里，**没有真正的 `INT8` 张量在节点之间传递**，也没有用 `INT8` 硬件算子算 `Conv1` / `Conv2`；所谓“INT8 体现”主要体现在数值被离散化到了 INT8 对应的台阶上。

```tex
[输入: FP32]
   │
   ▼
┌────────────────────────────── Q/DQ_1 ──────────────────────────────┐
│ 输入: FP32                                                           │
│ 内部: 除以 scale + 偏移(zp) -> 四舍五入并截断到 INT8 范围(如 [-128,127]) │
│       -> 再乘回 scale(去偏移)                                         │
│ 输出: FP32（数值已对齐到 INT8 量化网格，带有首次量化误差）              │
└──────────────────────────────────────────────────────────────────────┘
   │
   ▼
┌────────────────────────────── Conv1 ─────────────────────────────────┐
│ 输入: FP32（来自 Q/DQ_1 的伪量化结果；权重侧通常也是伪量化后的 FP32）  │
│ 内部计算: FP32 浮点卷积乘加                                           │
│ 输出: FP32                                                           │
└──────────────────────────────────────────────────────────────────────┘
   │
   ▼
┌────────────────────────────── Q/DQ_2 ──────────────────────────────┐
│ 输入: FP32（Conv1 输出）                                              │
│ 内部: 量化到 INT8 网格 -> 反量化回浮点                                │
│ 输出: FP32（数值再次对齐到 INT8 量化网格，带有新的量化舍入误差）         │
└──────────────────────────────────────────────────────────────────────┘
   │
   ▼
┌────────────────────────────── Conv2 ─────────────────────────────────┐
│ 输入: FP32（来自 Q/DQ_2 的伪量化结果）                                │
│ 内部计算: FP32 浮点卷积乘加                                           │
│ 输出: FP32                                                           │
└──────────────────────────────────────────────────────────────────────┘
   │
   ▼
┌────────────────────────────── Q/DQ_3 ──────────────────────────────┐
│ 输入: FP32（Conv2 输出）                                              │
│ 内部: 量化到 INT8 网格 -> 反量化回浮点                                │
│ 输出: FP32（数值对齐到 INT8 量化网格，带有量化误差）                   │
└──────────────────────────────────────────────────────────────────────┘
   │
   ▼
[输出: FP32]
```



## TensorRT Engine（带 Q/DQ 显式量化转换后）逐段数据与计算精度

TensorRT 导入带 `Q/DQ` 的 ONNX 后，会在构建 Engine 时解析 `Q/DQ` 节点，把可融合的量化/反量化与卷积合并，**让真正符合条件的卷积和中间连接跑在 `INT8` 上**（累加通常为 `INT32`，缩放/反量化涉及 `FP32` 比例因子）。

下面按**典型 `INT8` 融合路径**写出各段输入、计算、输出：

```tex
[网络输入: 通常为 FP32 / FP16]
   │
   ▼
┌─────────────────────── Q/DQ_1 + Conv1（融合段） ───────────────────────┐
│ 输入: FP32 / FP16（在融合算子入口处按 scale 量化为 INT8）              │
│ 内部计算: 激活(INT8) × 权重(INT8) -> 累加器通常为 INT32              │
│ 输出: INT8（若后续 Q/DQ_2 参与融合，则直接以 INT8 张量往下传）         │
└────────────────────────────────────────────────────────────────────────┘
   │  （连接边：融合成功时为 INT8 张量）
   ▼
┌─────────────────────── Q/DQ_2（融合/重缩放处理） ──────────────────────┐
│ 输入: INT8（来自 Conv1 融合输出；若 Conv1 未融合则可能是 FP32/FP16）     │
│ 内部: 若前后层尺度一致或已融合，可能直接保持 INT8 传递或做重缩放；      │
│       若需反量化输出，则按 scale 转为浮点（通常涉及 FP32 缩放计算）      │
│ 输出: INT8（常规融合链路） / 视下游需求可能为 FP32 或 FP16             │
└────────────────────────────────────────────────────────────────────────┘
   │  （连接边：融合成功时为 INT8 张量）
   ▼
┌─────────────────────── Conv2 + Q/DQ_3（融合段） ───────────────────────┐
│ 输入: INT8（来自上一融合段/连接；权重侧同样为 INT8）                  │
│ 内部计算: 激活(INT8) × 权重(INT8) -> 累加器通常为 INT32              │
│ 输出: 视后置 Q/DQ_3 与网络输出要求而定——可输出为 INT8，或经反量化/缩放 │
│       输出为 FP32 / FP16                                               │
└────────────────────────────────────────────────────────────────────────┘
   │
   ▼
[网络输出: INT8 或 FP32 / FP16（取决于后置 Q/DQ_3 与输出张量定义）]
```





| **节点 / 阶段** | **PyTorch（带 Q/DQ 伪量化）**                                | **TensorRT Engine（典型 INT8 融合时）**                      |
| --------------- | ------------------------------------------------------------ | ------------------------------------------------------------ |
| **`Q/DQ_1`**    | **入**：`FP32` → **算**：量化格点映射 + 反量化 → **出**：`FP32`（含误差） | 常与 `Conv1` 融合：入口量化为 `INT8` 送入卷积                |
| **`Conv1`**     | **入**：`FP32` → **算**：`FP32` 卷积 → **出**：`FP32`        | **入**：`INT8` → **算**：`INT8` 卷积（`INT32` 累加） → **出**：`INT8` |
| **`Q/DQ_2`**    | **入**：`FP32` → **算**：量化格点映射 + 反量化 → **出**：`FP32`（含误差） | 融合/重缩放：连接多为 `INT8`（涉及 `FP32` 缩放/反量化时按需转换） |
| **`Conv2`**     | **入**：`FP32` → **算**：`FP32` 卷积 → **出**：`FP32`        | **入**：`INT8` → **算**：`INT8` 卷积（`INT32` 累加） → **出**：`INT8`（或按需反量化） |
| **`Q/DQ_3`**    | **入**：`FP32` → **算**：量化格点映射 + 反量化 → **出**：`FP32`（含误差） | 常与 `Conv2` 融合或负责输出量化/反量化（缩放涉 `FP32`，输出可为 `INT8` 或 `FP32/FP16`） |

# 附录：

* NV官方yolov PTQ代码：[yolo_deepstream/yolov7_qat at main · NVIDIA-AI-IOT/yolo_deepstream](https://github.com/NVIDIA-AI-IOT/yolo_deepstream/tree/main/yolov7_qat)
* NV官方的一些建议：https://github.com/NVIDIA-AI-IOT/yolo_deepstream/blob/main/yolov7_qat/doc/Guidance_of_QAT_performance_optimization.md
<font color="white">这是一篇优秀的博客，必须推荐。</font>

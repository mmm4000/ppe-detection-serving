import os
import yaml
import tensorrt as trt

def build_trt_engine(
    onnx_path: str,
    engine_path: str,
    dynamic_batch: bool = False,
    input_shape: tuple = (1, 3, 224, 224),
    max_batch: int = 16,
    workspace_gb: int = 4
):
    print(f"目前 TensorRT 版本: {trt.__version__}")
    logger = trt.Logger(trt.Logger.WARNING)
    builder = trt.Builder(logger)

    # <--- 修改在這裡：改用 STRONGLY_TYPED 嚴格保留 ONNX 的 FP16 型別 --->
    flag = (
        1 << int(trt.NetworkDefinitionCreationFlag.STRONGLY_TYPED)
        if hasattr(trt.NetworkDefinitionCreationFlag, "STRONGLY_TYPED")
        else 0
    )
    network = builder.create_network(flag)
    parser = trt.OnnxParser(network, logger)

    with open(onnx_path, "rb") as f:
        if not parser.parse(f.read()):
            for error in range(parser.num_errors):
                print(parser.get_error(error))
            raise RuntimeError(f"ONNX 解析失敗: {onnx_path}")

    config = builder.create_builder_config()
    config.set_memory_pool_limit(trt.MemoryPoolType.WORKSPACE, workspace_gb * (1 << 30))

    if dynamic_batch:
        profile = builder.create_optimization_profile()
        input_name = network.get_input(0).name
        _, c, h, w = input_shape
        profile.set_shape(input_name, (1, c, h, w), (4, c, h, w), (max_batch, c, h, w))
        config.add_optimization_profile(profile)

    print(f"正在編譯 TensorRT Strongly Typed FP16 引擎: {engine_path} ...")
    serialized_engine = builder.build_serialized_network(network, config)
    if serialized_engine is None:
        raise RuntimeError(f"TensorRT 編譯失敗: {engine_path}")

    with open(engine_path, "wb") as f:
        f.write(serialized_engine)
    print(f"編譯完成！已儲存至: {engine_path}\n")

def export_all_to_tensorrt(config_path: str = "configs/config.yaml"):
    with open(config_path, "r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f)

    # 1. Stage 1 行人偵測模型 (固定 1x3x1920x1920)
    p_cfg = cfg["models"]["person"]
    build_trt_engine(
        onnx_path=p_cfg["onnx_path"],
        engine_path=p_cfg["pt_path"].replace(".pt", ".engine"),
        dynamic_batch=False,
        workspace_gb=4
    )

    # 2 & 3. Stage 2 安全帽與背心分類模型 (動態 Batch 1~16, 224x224)
    for key in ["helmet", "vest"]:
        m_cfg = cfg["models"][key]
        imgsz = m_cfg["imgsz"]
        build_trt_engine(
            onnx_path=m_cfg["onnx_path"],
            engine_path=m_cfg["pt_path"].replace(".pt", ".engine"),
            dynamic_batch=True,
            input_shape=(1, 3, imgsz, imgsz),
            max_batch=16,
            workspace_gb=2
        )

if __name__ == "__main__":
    export_all_to_tensorrt()
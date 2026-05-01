"""
预留扩展接口：后续可在这里添加更多分析函数。

建议约定：
1. 每个插件函数输入 frame, binary, contours, detections, cfg。
2. 输出 dict，key 会被追加到 CSV 中。
3. 不直接修改原始视频，只返回可复用的中间数据或绘图层。

示例：
def custom_feature(frame, binary, contours, detections, cfg):
    return {"custom_value": 0}
"""

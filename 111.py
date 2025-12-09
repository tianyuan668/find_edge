import numpy as np
import matplotlib.pyplot as plt

# 输入的点数据
points = [(954.5983146067416, 725.0), (954.0535714285714, 745.0), (954.7162921348314, 765.0),
          (955.8928571428571, 785.0), (955.9446022727273, 805.0), (956.4320652173913, 825.0),
          (955.9303571428571, 845.0), (953.0449101796407, 865.0), (952.7738095238095, 885.0),
          (950.1785714285714, 905.0), (949.9971698113208, 925.0), (948.0567375886525, 945.0),
          (947.9131652661065, 965.0), (946.0882352941177, 985.0), (945.7355769230769, 1005.0),
          (945.0115979381443, 1025.0), (945.0130662020906, 1045.0), (944.9837461300309, 1065.0),
          (944.7527472527472, 1085.0), (942.9726720647774, 1105.0), (943.0727848101266, 1125.0),
          (941.9621212121212, 1145.0), (941.9137168141593, 1165.0), (941.9342105263158, 1185.0)]


# 原始拟合函数（保持不变）
def fit_line_and_find_max_distance(points):
    # 分离x和y坐标（保持原样，第一个值是y，第二个值是x）
    y = np.array([p[0] for p in points])  # 注意：这里p[0]是y坐标（垂直方向）
    x = np.array([p[1] for p in points])  # 这里p[1]是x坐标（水平方向）

    # 拟合直线 y = mx + b（y是垂直方向，x是水平方向）
    m, b = np.polyfit(x, y, 1)  # 注意：这里仍然是y=f(x)的拟合

    print(f"拟合直线方程: y = {m:.6f}x + {b:.6f}")

    # 计算每个点到直线的距离
    # 点到直线 Ax + By + C = 0 的距离公式: |Ax0 + By0 + C| / sqrt(A² + B²)
    # 将 y = mx + b 转换为标准形式: mx - y + b = 0
    # 所以 A = m, B = -1, C = b
    A = m
    B = -1
    C = b

    distances = []
    for point in points:
        x0, y0 = point[1], point[0]  # 注意：x0是水平坐标，y0是垂直坐标
        # 计算点到直线的距离
        distance = abs(A * x0 + B * y0 + C) / np.sqrt(A ** 2 + B ** 2)
        distances.append(distance)

    distances = np.array(distances)

    # 找到最大距离和对应点
    max_distance = np.max(distances)
    max_index = np.argmax(distances)
    max_point = points[max_index]

    print(f"\n离直线最远的点: 索引 {max_index}, 坐标 (y={max_point[0]:.2f}, x={max_point[1]:.2f})")
    print(f"最大像素距离: {max_distance:.6f} 像素")

    return m, b, distances, max_distance, max_index


# 修改后的可视化函数（仅交换坐标轴显示）
def visualize_fit_swapped_axes(points, m, b, max_index, method_name="最小二乘法"):
    """
    仅修改可视化部分：交换X轴和Y轴的显示
    计算逻辑保持不变
    """
    # 提取坐标（保持原样）
    y_vals = np.array([p[0] for p in points])  # 垂直坐标
    x_vals = np.array([p[1] for p in points])  # 水平坐标

    plt.figure(figsize=(12, 8))

    # 绘制原始点 - 交换X和Y坐标显示
    plt.scatter(x_vals, y_vals, color='blue', label='原始点', s=50)
    # 注意：这里显示时，x_vals在X轴，y_vals在Y轴

    # 绘制拟合直线 - 注意这里要生成对应的点
    # 直线方程是 y = m*x + b，其中y是垂直方向，x是水平方向
    x_line = np.linspace(min(x_vals), max(x_vals), 100)
    y_line = m * x_line + b
    plt.plot(x_line, y_line, color='red', linewidth=2, label=f'拟合直线 ({method_name})')

    # 高亮显示离直线最远的点
    max_point = points[max_index]
    max_y, max_x = max_point[0], max_point[1]
    plt.scatter(max_x, max_y, color='green', s=150,
                label='离直线最远的点', marker='*', edgecolors='black', linewidth=2)

    # 绘制从最远点到直线的垂线
    # 对于直线 y = mx + b，垂足计算公式：
    x_proj = (max_x + m * (max_y - b)) / (1 + m ** 2)
    y_proj = m * x_proj + b
    plt.plot([max_x, x_proj], [max_y, y_proj],
             color='orange', linestyle='--', linewidth=2, label='垂线距离')

    # 设置坐标轴标签（交换显示）
    plt.xlabel('X坐标 (水平方向)')
    plt.ylabel('Y坐标 (垂直方向)')
    plt.title(f'{method_name}拟合直线 - 交换坐标轴显示')
    plt.legend()
    plt.grid(True, alpha=0.3)

    # 添加统计信息文本框
    stats_text = f'直线方程: y = {m:.3f}x + {b:.3f}\n'

    # 计算距离统计
    A = m
    B = -1
    C = b
    distances = []
    for point in points:
        x0, y0 = point[1], point[0]  # x0是水平坐标，y0是垂直坐标
        distance = abs(A * x0 + B * y0 + C) / np.sqrt(A ** 2 + B ** 2)
        distances.append(distance)

    max_dist = np.max(distances)
    avg_dist = np.mean(distances)
    std_dist = np.std(distances)

    stats_text += f'最大距离: {max_dist:.3f} 像素\n'
    stats_text += f'平均距离: {avg_dist:.3f} 像素\n'
    stats_text += f'距离标准差: {std_dist:.3f} 像素'

    plt.text(0.02, 0.98, stats_text, transform=plt.gca().transAxes,
             verticalalignment='top', bbox=dict(boxstyle='round', facecolor='wheat', alpha=0.8))

    plt.tight_layout()
    plt.show()


# 对比函数：显示原始和交换坐标轴的两个图形
def compare_visualizations(points, m, b, max_index):
    """
    对比显示原始坐标轴和交换坐标轴的图形
    """
    # 提取坐标
    y_vals = np.array([p[0] for p in points])
    x_vals = np.array([p[1] for p in points])

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(16, 6))

    # 子图1：原始显示（y在Y轴，x在X轴）
    ax1.scatter(x_vals, y_vals, color='blue', label='原始点', s=50)
    x_line = np.linspace(min(x_vals), max(x_vals), 100)
    y_line = m * x_line + b
    ax1.plot(x_line, y_line, color='red', linewidth=2, label='拟合直线')

    # 最远点
    max_point = points[max_index]
    max_y, max_x = max_point[0], max_point[1]
    ax1.scatter(max_x, max_y, color='green', s=150, marker='*',
                edgecolors='black', linewidth=2, label='最远点')

    # 垂线
    x_proj = (max_x + m * (max_y - b)) / (1 + m ** 2)
    y_proj = m * x_proj + b
    ax1.plot([max_x, x_proj], [max_y, y_proj], color='orange',
             linestyle='--', linewidth=2, label='垂线距离')

    ax1.set_xlabel('X坐标 (水平方向)')
    ax1.set_ylabel('Y坐标 (垂直方向)')
    ax1.set_title('原始坐标轴显示')
    ax1.legend()
    ax1.grid(True, alpha=0.3)

    # 子图2：交换坐标轴显示（y在X轴，x在Y轴）
    ax2.scatter(y_vals, x_vals, color='blue', label='原始点', s=50)

    # 注意：直线方程是 y = mx + b，交换坐标后需要重新计算
    # 当显示为 (y, x) 时，实际上是显示 x = (y - b)/m
    # 但为了保持直线显示正确，我们生成对应的点
    y_line2 = np.linspace(min(y_vals), max(y_vals), 100)
    x_line2 = (y_line2 - b) / m if m != 0 else np.full_like(y_line2, np.nan)
    ax2.plot(y_line2, x_line2, color='red', linewidth=2, label='拟合直线')

    # 最远点（交换坐标）
    ax2.scatter(max_y, max_x, color='green', s=150, marker='*',
                edgecolors='black', linewidth=2, label='最远点')

    # 垂线（交换坐标）
    ax2.plot([max_y, y_proj], [max_x, x_proj], color='orange',
             linestyle='--', linewidth=2, label='垂线距离')

    ax2.set_xlabel('Y坐标 (垂直方向)')
    ax2.set_ylabel('X坐标 (水平方向)')
    ax2.set_title('交换坐标轴显示')
    ax2.legend()
    ax2.grid(True, alpha=0.3)

    plt.tight_layout()
    plt.show()


# 主程序
def main():
    print("=" * 60)
    print("直线拟合与离群点检测")
    print("=" * 60)

    # 执行拟合计算（保持不变）
    m, b, distances, max_dist, max_idx = fit_line_and_find_max_distance(points)

    print("\n" + "=" * 60)
    print("可视化显示:")
    print("-" * 60)

    # 显示交换坐标轴后的图形
    print("\n显示交换坐标轴后的图形:")
    visualize_fit_swapped_axes(points, m, b, max_idx, "最小二乘法")

    # 对比显示两个版本
    print("\n对比显示原始和交换坐标轴:")
    compare_visualizations(points, m, b, max_idx)

    # 输出详细数据
    print("\n" + "=" * 60)
    print("详细数据:")
    print("-" * 60)
    print("索引 | Y坐标  | X坐标  | 到直线距离")
    print("-" * 45)
    for i, (point, dist) in enumerate(zip(points, distances)):
        y, x = point
        print(f"{i:3d} | {y:7.2f} | {x:7.2f} | {dist:.6f}")


if __name__ == "__main__":
    main()
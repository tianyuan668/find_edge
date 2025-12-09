import cv2
import numpy as np
import numpy as np
import math

def distance_to_line_slope_intercept(point, slope, intercept):
    """
    计算点到斜截式方程(y = mx + b)直线的距离。

    参数:
        point: 一个包含点坐标(x, y)的元组。
        slope: 直线的斜率(m)。
        intercept: 直线在y轴上的截距(b)。

    返回:
        点到直线的距离。
    """
    if slope==math.inf:
        return abs(point[0]-intercept)
    else:
        x0, y0 = point
        numerator = abs(slope * x0 - y0 + intercept)
        denominator = math.sqrt(slope**2 + 1)
        distance = numerator / denominator
        return distance

class Caliper:
    def __init__(self, threshold=40, start_point=(0, 0),
                 end_point=(100, 0)):
        """
        初始化卡尺工具
        threshold: 边缘检测阈值
        """
        self.threshold = threshold
        self.start_point = start_point
        self.end_point = end_point
        self.slope = 0
        self.intercept = 0
    def find_edge(self,
                  img,width,
                  polarity = 'BlackToWhite',
                  ):
        """
        在指定的搜索线上寻找边缘
        img: 输入图像
        start_point: 搜索起点 (x,y)
        end_point: 搜索终点 (x,y)
        width: 卡尺宽度
        """
        # 计算搜索线的方向向量
        dx = self.end_point[0] - self.start_point[0]
        dy = self.end_point[1] - self.start_point[1]
        length = np.sqrt(dx * dx + dy * dy)

        # 计算垂直方向
        nx = -dy / length
        ny = dx / length
        if abs(nx) > 1e-10:  # 避免除以零
            self.slope = ny / nx
            self.intercept = self.start_point[1] - self.slope * self.start_point[0]
            slope_intercept_eq = f"y = {self.slope:.4f}*x + {self.intercept:.4f}"
            print(slope_intercept_eq)
        else:
            self.slope = math.inf
            self.intercept = self.start_point[0]
            slope_intercept_eq = "x = {:.2f} (垂直线，斜率不存在)".format(self.start_point[0])
            print(slope_intercept_eq)
        # 创建采样点
        points = []
        edges = []
        distances = []
        # 生成卡尺采样点,卡尺中线
        for i in range(-width//2, width//2 + 1):
        # for i in range(0, 1):
            x_offset = i * nx
            y_offset = i * ny

            # 在搜索线上采样,100等分
            for t in np.linspace(0, 1, 100):
                x = int(self.start_point[0] + t * dx + x_offset)
                y = int(self.start_point[1] + t * dy + y_offset)

                if 0 <= x < img.shape[1] and 0 <= y < img.shape[0]:
                    points.append((x, y))


        # 获取采样点的灰度值
        intensities = [img[p[1], p[0]] for p in points]

        # 计算梯度
        gradient = []
        for i in range(0,len(intensities)):
            if i == 0:
                gradient.append(0)
            else:
                gradient.append(int(intensities[i]) -int(intensities[i-1]))

        # print(gradient)


        # 寻找边缘（梯度峰值）
        edge_indices = []
        for i in range(1, len(gradient) - 1):
            if polarity == 'BlackToWhite':
                if abs(gradient[i]) > self.threshold and gradient[i]>0:#由暗到明
                    edge_indices.append(i)
            elif polarity == 'WhiteToBlack':
                if abs(gradient[i]) > self.threshold and gradient[i]<0:#由明到暗
                    edge_indices.append(i)

        # for idx in edge_indices:
        #     edges.append(points[idx])
        # 亚像素精确定位
        for idx in edge_indices:
            if idx > 0 and idx < len(points) - 1:
                x0, y0 = points[idx - 1]
                x1, y1 = points[idx]
                x2, y2 = points[idx + 1]

                # 使用抛物线拟合进行亚像素定位
                g0 = gradient[idx - 1]
                g1 = gradient[idx]
                g2 = gradient[idx + 1]

                # 计算亚像素偏移
                if (g0 + g2 - 2 * g1) != 0:
                    offset = 0.5 * (g0 - g2) / (g0 + g2 - 2 * g1)

                    # 计算精确位置
                    precise_x = x1 + offset * (x2 - x0) / 2
                    precise_y = y1 + offset * (y2 - y0) / 2
                    distance = distance_to_line_slope_intercept((precise_x, precise_y),self.slope,self.intercept)
                    edges.append((precise_x, precise_y))
                    distances.append(distance)
        return edges,distances
    def draw_results(self,
                     img,
                     edges=[],
                     width=20):
        """
        绘制结果
        """
        result = img.copy()
        if len(img.shape) == 2:
            result = cv2.cvtColor(result, cv2.COLOR_GRAY2BGR)

        # 画搜索区域
        cv2.arrowedLine(result,self.start_point,self.end_point,(255,0,0),1)

        # 画卡尺宽度
        dx = self.end_point[0] - self.start_point[0]
        dy = self.end_point[1] - self.start_point[1]
        length = np.sqrt(dx * dx + dy * dy)

        nx = -dy / length * width / 2
        ny = dx / length * width / 2

        p1 = (int(self.start_point[0] + nx), int(self.start_point[1] + ny))
        p2 = (int(self.start_point[0] - nx), int(self.start_point[1] - ny))
        p3 = (int(self.end_point[0] - nx), int(self.end_point[1] - ny))
        p4 = (int(self.end_point[0] + nx), int(self.end_point[1] + ny))

        cv2.line(result, p1, p2, (0, 255, 0), 1)
        cv2.line(result, p3, p4, (0, 255, 0), 1)
        cv2.line(result, p1, p4, (0, 255, 0), 1)
        cv2.line(result, p2, p3, (0, 255, 0), 1)

        # 画边缘点
        for edge in edges:
            cv2.circle(result, (int(edge[0]), int(edge[1])), 2, (0, 0, 255), -1)

        return result

class Find_edge:
    def __init__(self):
        self.points = []
        self.result_start = []
        self.result_end = []
        self.result_img = []
    def find_edge_vertical(self,img,start_x,start_y,end_x,end_y,interval,width,threshold,shizhong,polarity):
        self.result_img = img
        for i in range(start_y, end_y, interval):
            self.points.append([(start_x, i), (end_x, i)])
        for point_ in self.points:
            # 创建卡尺工具
            caliper = Caliper(threshold=threshold, start_point=point_[0], end_point=point_[1])

            # 查找边缘
            # edges = caliper.find_edge(img, polarity= polarity)
            edges,distances = caliper.find_edge(img, width,polarity=polarity)
            self.result_start.append(edges[distances.index(min(distances))])
            self.result_end.append(edges[distances.index(max(distances))])
            # 绘制结果
            if shizhong=="start":
                self.result_img = caliper.draw_results(self.result_img, self.result_start, width=width)
            elif shizhong=="end":
                self.result_img = caliper.draw_results(self.result_img, self.result_end, width=width)
        return self.result_start,self.result_end,self.result_img
    def find_edge(self,img,start_x,start_y,end_x,end_y,interval,width,threshold,shizhong,polarity):
        self.result_img = img
        caliper = Caliper(threshold=threshold, start_point=(start_x,start_y), end_point=(end_x,end_y))
        # 查找边缘
        # edges = caliper.find_edge(img, polarity= polarity)
        edges,distances = caliper.find_edge(img, width,polarity=polarity)
        self.result_start.append(edges[distances.index(min(distances))])
        self.result_end.append(edges[distances.index(max(distances))])
        # 绘制结果
        if shizhong=="start":
            self.result_img = caliper.draw_results(self.result_img, self.result_start, width=width)
        elif shizhong=="end":
            self.result_img = caliper.draw_results(self.result_img, self.result_end, width=width)
        return self.result_start,self.result_end,self.result_img
    def fit_line_and_calculate_distances(self,points):
        """
        拟合点集的直线并计算每个点到直线的距离

        参数:
        points: 点集列表，格式为[(x1, y1), (x2, y2), ...]

        返回:
        distances: 每个点到直线的距离列表
        line_eq: 拟合的直线方程参数 (A, B, C)，对应直线方程 Ax + By + C = 0
        """

        # 提取x和y坐标
        x_coords = np.array([point[0] for point in points])
        y_coords = np.array([point[1] for point in points])

        # 使用最小二乘法拟合直线 y = kx + b
        # 转化为向量形式进行矩阵运算
        A = np.vstack([x_coords, np.ones(len(x_coords))]).T
        k, b = np.linalg.lstsq(A, y_coords, rcond=None)[0]

        # 将直线方程转换为一般式 Ax + By + C = 0
        # 从 y = kx + b 得到 kx - y + b = 0，所以 A = k, B = -1, C = b
        A_param = k
        B_param = -1
        C_param = b

        # 计算每个点到直线的距离
        distances = []
        for point in points:
            x, y = point
            # 点到直线距离公式: |Ax + By + C| / sqrt(A² + B²) [1](@ref)
            distance = abs(A_param * x + B_param * y + C_param) / math.sqrt(A_param ** 2 + B_param ** 2)
            distances.append(distance)

        return distances, (A_param, B_param, C_param)






if __name__ == "__main__":
    # 读取图像
    img = cv2.imread(r'E:\code\tuxiangchuli\4.jpg', cv2.IMREAD_GRAYSCALE)


    #distances, line_params = fit_line_and_calculate_distances(result)
    Find_edge = Find_edge()
    result_start,result_end,result_img = Find_edge.find_edge(img,850,850,1400,1400,20,20,100,"end",'BlackToWhite')
    cv2.imwrite('Result.jpg', result_img)
    distances, line_params = Find_edge.fit_line_and_calculate_distances(result_start)
    # 输出结果
    A, B, C = line_params
    print(f"拟合直线方程: {A:.6f}x + {B:.1f}y + {C:.6f} = 0")
    print(f"或者表示为: y = {(-A / B):.6f}x + {(-C / B):.6f}")
    print("\n各点到直线的距离:")

    max_distance = 0
    max_index = 0

    for i, (point, distance) in enumerate(zip(result_start, distances)):
        print(f"点{i + 1:2d}: ({point[0]:.2f}, {point[1]:.1f}) -> 距离: {distance:.6f}")
        if distance > max_distance:
            max_distance = distance
            max_index = i

    print(f"\n最远点: 点{max_index + 1} ({result_start[max_index][0]:.2f}, {result_start[max_index][1]:.1f})")
    print(f"最大距离: {max_distance:.6f}")
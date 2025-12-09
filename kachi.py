import cv2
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
    def find_edge(self,
                  img,
                  polarity = 'BlackToWhite',
                  width = 20,):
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
            slope = ny / nx
            intercept = self.start_point[1] - slope * self.start_point[0]
            slope_intercept_eq = f"y = {slope:.4f}*x + {intercept:.4f}"
            print(slope_intercept_eq)
        else:
            
            slope_intercept_eq = "x = {:.2f} (垂直线，斜率不存在)".format(x0)
        # 创建采样点
        points = []
        edges = []

        # 生成卡尺采样点,卡尺中线
        for i in range(0,1):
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

                    edges.append((precise_x, precise_y))
        return edges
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
if __name__ == "__main__":
    # 读取图像
    img = cv2.imread(r'E:\code\tuxiangchuli\2.jpg', cv2.IMREAD_GRAYSCALE)

    # 定义搜索区域
    start_point = (800, 800)
    end_point = (1000, 1000)

    # 创建卡尺工具
    caliper = Caliper(threshold=40,start_point=start_point,end_point=end_point)

    # 查找边缘
    edges = caliper.find_edge(img, polarity= 'BlackToWhite')
    for edge in edges:
        di = distance_to_line_slope_intercept(edge,-1,1600)
    # 绘制结果
    result = caliper.draw_results(img, edges, width=20)

    # # 显示结果
    # cv2.imshow('Result', result)
    # cv2.waitKey(0)
    # cv2.destroyAllWindows()
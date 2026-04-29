
import numpy as np

def roi_pooling(feature_map, roi, output_size=(2, 2)):
    """
    Simulate RoI Pooling operation
    
    Args:
        feature_map: 2D numpy array (H, W)
        roi: list [x, y, w, h] - tọa độ và kích thước của RoI
        output_size: tuple (out_h, out_w) - kích thước output mong muốn
    
    Returns:
        pooled_features: 2D numpy array after RoI pooling
    """
    x, y, w, h = roi
    
    
    x = int(round(x))
    y = int(round(y))
    w = int(round(w))
    h = int(round(h))
    
   
    H, W = feature_map.shape
    x = max(0, min(x, W - 1))
    y = max(0, min(y, H - 1))
    w = min(w, W - x)
    h = min(h, H - y)
    
   
    roi_region = feature_map[y:y+h, x:x+w]
    roi_h, roi_w = roi_region.shape
    
    out_h, out_w = output_size
    
    
    bin_h = roi_h / out_h
    bin_w = roi_w / out_w
    
    pooled_output = np.zeros((out_h, out_w))
    
   
    for i in range(out_h):
        for j in range(out_w):
           
            y_start = int(i * bin_h)
            y_end = int((i + 1) * bin_h) if i < out_h - 1 else roi_h
            x_start = int(j * bin_w)
            x_end = int((j + 1) * bin_w) if j < out_w - 1 else roi_w
            
            
            bin_region = roi_region[y_start:y_end, x_start:x_end]
            if bin_region.size > 0:
                pooled_output[i, j] = np.max(bin_region)
    
    return pooled_output



print("\n" + "=" * 50)
print("KẾT QUẢ BÀI TẬP 2: RoI Pooling Implementation")
print("=" * 50)


np.random.seed(42)
feature_map = np.random.randn(16, 16) * 10
feature_map = np.abs(feature_map)  


roi = [5, 2, 8, 10]  # x=5, y=2, width=8, height=10
output_size = (2, 2)

print(f"Feature map shape: {feature_map.shape}")
print(f"RoI: {roi} (x, y, w, h)")
print(f"Output size: {output_size}")
print("-" * 50)


result = roi_pooling(feature_map, roi, output_size)

print(f"RoI Pooling result (2×2):")
print(result)
print(f"Result shape: {result.shape}")


print("\n" + "-" * 50)
print("Chi tiết từng bin:")
print(f"Bin (0,0) top-left     : {result[0,0]:.4f}")
print(f"Bin (0,1) top-right    : {result[0,1]:.4f}")
print(f"Bin (1,0) bottom-left  : {result[1,0]:.4f}")
print(f"Bin (1,1) bottom-right : {result[1,1]:.4f}")

print("=" * 50)
print(" Hoạt động: Chia RoI thành 4 vùng, mỗi vùng lấy giá trị max")
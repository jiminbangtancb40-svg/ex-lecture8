
def calculate_transposed_conv_output(W_in, K, S, P):
    """
    Tính kích thước output của Transposed Convolution
    
    Args:
        W_in: kích thước đầu vào (height hoặc width)
        K: kernel size
        S: stride
        P: padding
    
    Returns:
        W_out: kích thước đầu ra
    """
    W_out = S * (W_in - 1) + K - 2 * P
    return W_out

W_in = 10      
K = 4          
S = 2          
P = 1         
in_channels = 128
out_filters = 64


H_out = calculate_transposed_conv_output(W_in, K, S, P)
W_out = calculate_transposed_conv_output(W_in, K, S, P)

print("=" * 50)
print("KẾT QUẢ BÀI TẬP 1: Transposed Convolution Output Size")
print("=" * 50)
print(f"Input size:           {W_in} × {W_in} × {in_channels}")
print(f"Kernel size:          {K}")
print(f"Stride:               {S}")
print(f"Padding:              {P}")
print(f"Number of filters:    {out_filters}")
print("-" * 50)
print(f"Output size:          {H_out} × {W_out} × {out_filters}")
print(f"Công thức:            W_out = {S} × ({W_in} - 1) + {K} - 2×{P}")
print(f"Tính toán:            W_out = {S} × {W_in - 1} + {K} - {2*P} = {H_out}")
print("=" * 50)


expected_result = (19, 19, 64)
print(f" ĐÁP ÁN: {H_out} × {W_out} × {out_filters}")
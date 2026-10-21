from project_hytorch_gpu.transformer_test.hytorch.transformer.masks import causal_mask

def test_causal_mask():
    T = 4
    m = causal_mask(T)
    assert m.shape == (1, 1, T, T)

    # 对角线以下应为 0（允许）
    assert m[0,0,1,0] == 0
    assert m[0,0,3,2] == 0

    # 未来位置应为负大数（禁止）
    assert m[0,0,0,1] < -1e8
    assert m[0,0,1,3] < -1e8

    print("✓ causal mask ok")

if __name__ == "__main__":
    test_causal_mask()

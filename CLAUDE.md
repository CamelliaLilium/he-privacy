# he-privacy — Project Context

课程：北京邮电大学《信息安全编程技术与实例开发》期末大作业（题目5：同态加密）

## 技术栈
- Python 3.10+
- Paillier PHE: 自实现（gmpy2 大数运算）
- CKKS FHE: TenSEAL 0.3.x（Microsoft SEAL Python 绑定）
- PPML: scikit-learn LogisticRegression + CKKS 加密推理
- 报告: XeLaTeX + ctex

## 模块依赖关系（单向，无循环）
- `he.ppml` → `he.ckks` → `tenseal`
- `he.paillier` → `gmpy2`
- `apps`, `benchmarks` → `he.*`

## 代码规范
- 类型注解：所有公开函数必须有 type hints
- tenseal 只在 `he/ckks/` 内部使用，不外泄到其他模块
- 核心运算纯函数，无全局状态
- 注释只写数学步骤的 WHY（如 `# λ = lcm(p-1, q-1)`）

## Git 规范
- Conventional Commits: `type(scope): description`
- **禁止 Co-Authored-By**，author 唯一：Pianran Guo <guopianran@bupt.edu.cn>
- 分支：feat/* / docs/* → dev → main

## 接口契约（各模块公开 API，不可随意更改）

### he.paillier
```python
kp = PaillierKeyPair.generate(bits=2048)
ct = kp.public.encrypt(m: int) -> CipherText
pt = kp.private.decrypt(ct: CipherText) -> int
ct_sum = ct_a + ct_b      # 同态加
ct_scaled = ct * k        # 标量乘（k: int）
```

### he.ckks
```python
ctx = CKKSContext.standard128()
enc = CKKSVector.encrypt(ctx, data: list[float]) -> CKKSVector
plain = enc.decrypt() -> list[float]
enc_sum = enc_a + enc_b
enc_dot = enc.dot(plain: list[float]) -> CKKSVector
```

### he.ppml
```python
clf = LogisticClassifier.train(X_train, y_train) -> LogisticClassifier
inf = EncryptedInference(ctx, clf.weights, clf.bias)
label = inf.predict(x: list[float]) -> int
metrics = inf.evaluate(X_test, y_test) -> dict
```

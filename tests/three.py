import torch
ok = True
a = torch.zeros(1, dtype=torch.int32, device="cuda")
v1 = a.any().item()
print("any() on zeros(1,int32) ->", v1, "expect False", "PASS" if v1 == False else "FAIL")
x = torch.ones(64, dtype=torch.int32, device="cuda")
v2 = int(x.int().sum().item())
print("ones(64).int().sum() ->", v2, "expect 64", "PASS" if v2 == 64 else "FAIL")
b = torch.tensor([1,0,1,0]*16, device="cuda")
v3 = int((b != 0).sum().item())
print("(x!=0).sum() ->", v3, "expect 32", "PASS" if v3 == 32 else "FAIL")
print("RESULT", "3/3 PASS" if (v1 == False and v2 == 64 and v3 == 32) else "FAIL")

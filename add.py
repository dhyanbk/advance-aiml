a = float(input("Enter first: "))
b = float(input("Enter second: "))
op = input("Enter + - * / : ")

if op == '+':
    print(a + b)
elif op == '-':
    print(a - b)
elif op == '*':
    print(a * b)
elif op == '/':
    print(a / b)
else:
    print("Invalid operator")

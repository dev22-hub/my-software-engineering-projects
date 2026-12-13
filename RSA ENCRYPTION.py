
message = input("Enter message: ")
encrypted = []
for ch in message.upper():
    if ch ==" ":
        encrypted.append(0)
    else:
        encrypted.append(ord(ch)-64)

n =1271
e = 17

message = []
for m in encrypted:
    c =( m ** e)%n
    message.append(c)
print(message)
    
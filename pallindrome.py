n = int(input("Enter a number: "))

if str(n) == str(n)[::-1]:
    print("Palindrome")
else:
    print("Not Palindrome")
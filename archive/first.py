print("hello from a file")

items= 'zero one two three'.split()
print(items)

example = 'python, jquery, javascript'
example.split(",")

a,b,c=example.split(",")
example='cs50.gachon.edu'
subdomain, domain, tld =example.split('.')

colors = ['red', 'blue', 'green', 'yellow']
result=''.join(colors)
result
result=' '.join(colors)
result='-'.join(colors)
result

result=[]
for i in range(10):
    result.append(i) ##append(): 리스트에 요소 추가
result

hi=[]
for i in range(10):
    if i%2==0:
        hi.append(i)
hi

result = [i for i in range(10)]
result=[i for i in range(10) if i%2==0]
result

world_1='hello'
world_2='world'
res=[i+j for i in world_1 for j in world_2]
res

re=[]
for i in world_1:
    for j in world_2:
        re.append(i+j)
re
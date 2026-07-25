import os
import yaml
from py2neo import Graph,Node,Relationship,NodeMatcher

graph = Graph("http://localhost:7474",auth=("neo4j","Neo4j"))

path="./license/"  #待读取的文件夹
path_list=os.listdir(path)
path_list.sort() #对读取的路径进行排序

for filename in path_list:
    filePath=os.path.join(path,filename)
    print(filePath)

    with open(filePath, 'r', encoding='utf-8') as f:
        data = yaml.load(stream=f, Loader=yaml.FullLoader)



    key_list = data.keys()
    keys=list(key_list)

    licname=data.get('key')
    matcher = NodeMatcher(graph)
    n="_.name=" + "\"" + licname + "\""
    value = matcher.match('licName').where(n).first()

    if value is None:
        licNameNode = Node('licName', **{"name":licname})
        graph.create(licNameNode)
    else:
        licNameNode=None

    for index,key in enumerate(keys):
        # item={item[0]:item[1]}
        if index==0:
            continue
        else:
            if(type(data.get(key))== str):
                continue
            level=data.get(key).get('level')
            level=str(level)
            n = "_.name=" + "\"" + level + "\""+" and _.attr="+ "\"" + key + "\""+" and _.belong="+ "\"" + licname + "\""
            value = matcher.match('level').where(n).first()
            if value is None:
                levelNode = Node('level', **{"name": level,"attr":key,"belong":licname})
                graph.create(levelNode)
            else:
                levelNode=None

            descrip=data.get(key).get('description')
            descrip1={}
            for i in descrip:
                descrip1.update(i)
            if licNameNode is not None:
                if levelNode is not None:
                    relat=Relationship(licNameNode,key,levelNode,**descrip1)
                    graph.create(relat)

import os
from py2neo import Graph,Node,Relationship,NodeMatcher
import pandas as pd

graph = Graph("http://localhost:7474",auth=("neo4j","Neo4j"))
df = pd.read_csv('license_new.csv',na_values="NaN")

conut=0
max=len(df)
while(conut<max):
    lic=df.loc[conut]
    conut+=1
    dic = lic.to_dict()
    key_list = dic.keys()
    keys=list(key_list)
    licName=dic.get("Name")
    categ=dic.get("Category")
    print(licName)
    matcher = NodeMatcher(graph)
    n = "_.name=" + "\"" + licName + "\""
    value = matcher.match('licName').where(n).first()

    if value is None:
        licNameNode = Node('licName', **{"name": licName,"category":categ})
        graph.create(licNameNode)
    else:
        licNameNode = None
    for index,key in enumerate(keys):
        if index == 0:
            continue
        else:
            level=dic.get(key)
            level=str(level)
            n = "_.name=" + "\"" + level + "\"" + " and _.attr=" + "\"" + key + "\"" + " and _.belong=" + "\"" + licName + "\""
            value = matcher.match('level').where(n).first()
            if value is None:
                levelNode = Node('level', **{"name": level, "attr": key, "belong": licName})
                graph.create(levelNode)
            else:
                levelNode = None
            if licNameNode is not None:
                if levelNode is not None:
                    relat = Relationship(licNameNode, key, levelNode)
                    graph.create(relat)

#licNode : labels: licName  ; attr:{name:--}
#levelNode: labels: level ; attr:{name:value,attr: key, belong: licNode}
# relat {name: key }

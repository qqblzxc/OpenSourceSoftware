from py2neo import Graph,Node,Relationship,NodeMatcher

graph = Graph("http://localhost:7474",auth=("neo4j","Neo4j"))
node_matcher = NodeMatcher(graph)

def setCompa(nodeA,nodeB):
    n1 = "_.name=" + "\"" + nodeA + "\""
    n2 ="_.name=" + "\"" + nodeB + "\""
    node1 = node_matcher.match("licName").where(n1).first()
    node2 = node_matcher.match("licName").where(n2).first()
    if node1 is not None:
        if node2 is not None:
            relation = Relationship(node1, "Compatible", node2)
            graph.create(relation)
            return True
    return False

setCompa('MIT', 'BSD-2-Clause')
setCompa('MIT', 'BSD-3-Clause')
setCompa('BSD-2-Clause', 'BSD-3-Clause')
setCompa('BSD-3-Clause', 'Apache-2.0')
setCompa('Apache-2.0', 'AFL-1.1')
setCompa('Zlib', 'Apache-2.0')
setCompa('libpng', 'Apache-2.0')
setCompa('AFL-1.1', 'OSL-3.0')
setCompa('Apache-2.0', 'LGPL-3.0-only')
setCompa('Apache-2.0', 'MPL-2.0')
setCompa('BSD-3-Clause', 'MPL-2.0')
setCompa('MPL-1.1', 'MPL-2.0')
setCompa('MPL-1.1', 'CDDL-1.0')
setCompa('MPL-2.0', 'LGPL-2.1-only')
setCompa('LGPL-2.1-only', 'LGPL-3.0-only')
setCompa('LGPL-2.1-only', 'GPL-2.0-only')
setCompa('GPL-2.0-only', 'GPL-3.0-only')
setCompa('LGPL-3.0-only', 'GPL-3.0-only')
setCompa('GPL-3.0-only', 'AGPL-3.0-only')

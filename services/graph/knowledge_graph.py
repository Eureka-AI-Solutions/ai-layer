"""
Neo4j knowledge graph storage and operations.
Stores entities as nodes and relationships as edges.
"""

from neo4j import AsyncGraphDatabase
from typing import cast, LiteralString
import config


class KnowledgeGraph:
    def __init__(self):
        self.driver = AsyncGraphDatabase.driver(
            config.NEO4J_URI,
            auth=(config.NEO4J_USER, config.NEO4J_PASSWORD),
        )

    async def close(self):
        await self.driver.close()

    async def add_section(self, doc_id: str, section_path: str, title: str) -> None:
        """Upsert a Section node and link it to its Document."""
        async with self.driver.session() as session:
            await session.run(
                """
                MERGE (d:Document {id: $doc_id})
                MERGE (s:Section {path: $path, doc_id: $doc_id})
                ON CREATE SET s.title = $title
                MERGE (s)-[:BELONGS_TO]->(d)
                """,
                doc_id=doc_id,
                path=section_path,
                title=title,
            )

    async def add_entities(self, entities: list[dict], document_id: str, section_path: str | None = None):
        """Upsert entities into the graph, optionally linking them to a section."""
        async with self.driver.session() as session:
            for ent in entities:
                await session.run(
                    """
                    MERGE (e:Entity {name: $name})
                    ON CREATE SET e.type = $type, e.description = $description
                    ON MATCH SET e.description = CASE
                        WHEN size(e.description) < size($description) THEN $description
                        ELSE e.description
                    END
                    WITH e
                    MERGE (d:Document {id: $doc_id})
                    MERGE (e)-[:MENTIONED_IN]->(d)
                    """,
                    name=ent["name"],
                    type=ent.get("type", "CONCEPT"),
                    description=ent.get("description", ""),
                    doc_id=document_id,
                )
                if section_path:
                    await session.run(
                        """
                        MATCH (e:Entity {name: $name})
                        MATCH (s:Section {path: $path, doc_id: $doc_id})
                        MERGE (e)-[:MENTIONED_IN_SECTION]->(s)
                        """,
                        name=ent["name"],
                        path=section_path,
                        doc_id=document_id,
                    )

    async def add_relationships(self, relationships: list[dict]):
        async with self.driver.session() as session:
            await session.run(
                """
                UNWIND $relationships AS rel
                MATCH (a:Entity {name: rel.source})
                MATCH (b:Entity {name: rel.target})
                MERGE (a)-[r:RELATED {type: rel.rel_type}]->(b)
                SET r.description = rel.description
                """,
                relationships=[
                    {
                        "source": rel["source"],
                        "target": rel["target"],
                        "rel_type": rel.get("relationship", "RELATED_TO"),
                        "description": rel.get("description", ""),
                    }
                    for rel in relationships
                ]
            )

    async def delete_document_entities(self, document_id: str):
        """Remove entities, sections, and document node for this document."""
        async with self.driver.session() as session:
            # Remove MENTIONED_IN_SECTION edges and orphaned section links
            await session.run(
                """
                MATCH (s:Section {doc_id: $doc_id})
                DETACH DELETE s
                """,
                doc_id=document_id,
            )
            # Remove MENTIONED_IN edges; delete entities with no remaining docs
            await session.run(
                """
                MATCH (e:Entity)-[r:MENTIONED_IN]->(d:Document {id: $doc_id})
                DELETE r
                WITH e
                WHERE NOT (e)-[:MENTIONED_IN]->()
                DETACH DELETE e
                """,
                doc_id=document_id,
            )
            # Clean up the document node
            await session.run(
                "MATCH (d:Document {id: $doc_id}) DETACH DELETE d",
                doc_id=document_id,
            )

    async def search(
        self, query_entities: list[str], document_ids: list[str], max_hops: int = 2
    ) -> list[dict]:
        """graph-aware retrieval: match entities, then traverse N hops. seeds and results stay in the selected documents"""
        async with self.driver.session() as session:
            # Find matching entities (case-insensitive partial match)
            result = await session.run(cast(LiteralString, 
                """
                UNWIND $names AS name
                MATCH (e:Entity)-[:MENTIONED_IN]->(d0:Document)
                WHERE toLower(e.name) CONTAINS toLower(name) AND d0.id IN $doc_ids
                WITH DISTINCT e
                CALL {
                    WITH e
                    MATCH path = (e)-[*1..""" + str(max_hops) + """]->(related)
                    WHERE related:Entity
                    RETURN related, relationships(path) AS rels
                    UNION
                    WITH e
                    RETURN e AS related, [] AS rels
                }
                WITH DISTINCT related, rels
                MATCH (related)-[:MENTIONED_IN]->(d:Document)
                WHERE d.id IN $doc_ids
                RETURN related.name AS name,
                       related.type AS type,
                       related.description AS description,
                       collect(DISTINCT d.id) AS document_ids,
                       size(rels) AS distance
                ORDER BY distance ASC
                LIMIT 20
                """),
                names=query_entities,
                doc_ids=document_ids,
            )
            records = [r.data() async for r in result]
            return records

    async def get_entity_context(self, entity_name: str) -> dict:
        """Get full context for an entity: neighbors, relationships, documents."""
        async with self.driver.session() as session:
            result = await session.run(
                """
                MATCH (e:Entity {name: $name})
                OPTIONAL MATCH (e)-[r]->(neighbor:Entity)
                OPTIONAL MATCH (e)-[:MENTIONED_IN]->(d:Document)
                RETURN e.name AS name,
                       e.type AS type,
                       e.description AS description,
                       collect(DISTINCT {
                           name: neighbor.name,
                           type: neighbor.type,
                           relationship: type(r)
                       }) AS neighbors,
                       collect(DISTINCT d.id) AS document_ids
                """,
                name=entity_name,
            )
            record = await result.single()
            return record.data() if record else {}

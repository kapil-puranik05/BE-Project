// Lineage graph (report Table 4.1). Relationships:
//   (Client)-[:PRODUCED]->(Update)-[:IN_ROUND]->(Round)
//   (Update)-[:INPUT_TO {weight}]->(Aggregation)-[:PRODUCED]->(GlobalModel)
//   (GlobalModel)-[:PREVIOUS_FOR]->(Aggregation)-[:IN_ROUND]->(Round)
//   (GlobalModel)-[:BASE_OF]->(Update)
//   (GlobalModel)-[:DEPLOYED_AS]->(Deployment)-[:ROLLBACK_OF]->(Deployment)

CREATE CONSTRAINT client_id IF NOT EXISTS FOR (n:Client) REQUIRE n.client_id IS UNIQUE;
CREATE CONSTRAINT round_id IF NOT EXISTS FOR (n:Round) REQUIRE n.round_id IS UNIQUE;
CREATE CONSTRAINT update_id IF NOT EXISTS FOR (n:Update) REQUIRE n.update_id IS UNIQUE;
CREATE CONSTRAINT aggregation_id IF NOT EXISTS FOR (n:Aggregation) REQUIRE n.aggregation_id IS UNIQUE;
CREATE CONSTRAINT model_id IF NOT EXISTS FOR (n:GlobalModel) REQUIRE n.model_id IS UNIQUE;
CREATE CONSTRAINT deployment_id IF NOT EXISTS FOR (n:Deployment) REQUIRE n.deployment_id IS UNIQUE;

CREATE INDEX round_lookup IF NOT EXISTS FOR (n:Round) ON (n.experiment_id, n.round);
CREATE INDEX model_lookup IF NOT EXISTS FOR (n:GlobalModel) ON (n.experiment_id, n.version);

#!/usr/bin/env python3
"""
Python orchestration script to run BigQuery transformations for Curated & Feature Layers.
Reads statements from features.sql and runs them.
"""

import argparse
import logging
import os
import sys
from google.cloud import bigquery

# Configure Logging
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
    handlers=[logging.StreamHandler(sys.stdout)]
)
logger = logging.getLogger(__name__)


def run_sql_transformation(project_id: str, sql_file_path: str) -> None:
    """Reads SQL statements from a file and runs them in BigQuery.

    Args:
        project_id (str): GCP Project ID.
        sql_file_path (str): Path to features.sql file.
    """
    logger.info(f"Initializing BigQuery client for project {project_id}...")
    bq_client = bigquery.Client(project=project_id)
    
    if not os.path.exists(sql_file_path):
        logger.error(f"SQL file not found at {sql_file_path}")
        raise FileNotFoundError(f"Missing SQL file: {sql_file_path}")
        
    with open(sql_file_path, "r", encoding="utf-8") as f:
        sql_content = f.read()
        
    # Split queries by semicolon. We filter out empty queries.
    # Note: simple splitting by ';' works if there are no semicolons inside strings.
    queries = [q.strip() for q in sql_content.split(";") if q.strip()]
    
    logger.info(f"Loaded {len(queries)} SQL statement(s) from {sql_file_path}")
    
    for idx, query in enumerate(queries, 1):
        # Extract first line for logging context
        query_lines = query.split("\n")
        context_line = next((line.strip() for line in query_lines if line.strip() and not line.strip().startswith("--")), "Query")
        logger.info(f"Executing statement {idx}/{len(queries)}: '{context_line[:60]}...'")
        
        try:
            query_job = bq_client.query(query)
            # Wait for query to finish
            query_job.result()
            logger.info(f"Statement {idx} executed successfully.")
        except Exception as e:
            logger.error(f"Failed to execute statement {idx}: {e}")
            logger.debug(f"Offending query:\n{query}")
            raise


def main():
    parser = argparse.ArgumentParser(description="Run BigQuery data transformations.")
    parser.add_argument("--project-id", required=True, help="GCP Project ID")
    parser.add_argument("--sql-path", default="features.sql", help="Path to SQL transformation file")
    
    args = parser.parse_args()
    
    # Resolve sql path relative to script location if default or not found
    sql_path = args.sql_path
    if not os.path.isabs(sql_path) and not os.path.exists(sql_path):
        script_dir = os.path.dirname(os.path.abspath(__file__))
        sql_path = os.path.join(script_dir, sql_path)
        
    try:
        run_sql_transformation(project_id=args.project_id, sql_file_path=sql_path)
        logger.info("Data Engineering Layer transformation completed successfully!")
    except Exception as e:
        logger.critical(f"Data transformation pipeline failed: {e}")
        sys.exit(1)


if __name__ == "__main__":
    main()

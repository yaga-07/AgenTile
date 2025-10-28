from pymongo import MongoClient, errors, UpdateOne, InsertOne, DeleteOne, DeleteMany
from pymongo.collection import Collection
from typing import List, Dict, Any, Optional, Union
import logging

# Disable MongoDB debug logging
logging.getLogger("pymongo").setLevel(logging.WARNING)
logging.getLogger("pymongo.command").setLevel(logging.WARNING)
logging.getLogger("pymongo.connection").setLevel(logging.WARNING)
logging.getLogger("pymongo.server").setLevel(logging.WARNING)
logging.getLogger("pymongo.server_selection").setLevel(logging.WARNING)
logging.getLogger("pymongo.topology").setLevel(logging.WARNING)

class MongoDBManager:
    def __init__(self, uri: str, database: str):
        """Initialize MongoDB connection with error handling"""
        try:
            # Use shorter timeout for faster fallback (2 seconds)
            # Add tlsAllowInvalidCertificates for local dev with cloud MongoDB/Firestore
            self.client = MongoClient(
                uri, 
                serverSelectionTimeoutMS=6000, 
                connectTimeoutMS=6000,
                tlsAllowInvalidCertificates=True  # Allow self-signed certs for dev
            )
            self.db = self.client[database]
            # Check if connection is successful
            self.client.server_info()
        except errors.ServerSelectionTimeoutError as e:
            raise Exception(f"MongoDB connection failed: {e}")

    def get_collection(self, collection: str) -> Collection:
        """Get a MongoDB collection"""
        return self.db[collection]

    def insert_one(self, collection: str, data: Dict[str, Any]) -> Optional[str]:
        """Insert a single document with error handling"""
        try:
            result = self.get_collection(collection).insert_one(data)
            return str(result.inserted_id)
        except errors.PyMongoError as e:
            print(f"Insert one failed: {e}")
            return None

    def insert_many(self, collection: str, data: List[Dict[str, Any]]) -> Optional[List[str]]:
        """Insert multiple documents with error handling"""
        try:
            result = self.get_collection(collection).insert_many(data, ordered=False)
            return [str(id) for id in result.inserted_ids]
        except errors.BulkWriteError as e:
            print(f"Insert many failed: {e}")
            return None

    def find_one(self, collection: str, query: Dict[str, Any], projection: Optional[Dict[str, Any]] = None) -> Optional[Dict[str, Any]]:
        """Find a single document with error handling"""
        try:
            return self.get_collection(collection).find_one(query, projection)
        except errors.PyMongoError as e:
            print(f"Find one failed: {e}")
            return None

    def find_many(self, collection: str, query: Dict[str, Any], projection: Optional[Dict[str, Any]] = None, limit: int = 0) -> List[Dict[str, Any]]:
        """Find multiple documents with error handling"""
        try:
            return list(self.get_collection(collection).find(query, projection).limit(limit))
        except errors.PyMongoError as e:
            print(f"Find many failed: {e}")
            return []

    def update_one(self, collection: str, query: Dict[str, Any], update: Dict[str, Any]) -> int:
        """Update a single document with error handling"""
        try:
            result = self.get_collection(collection).update_one(query, {'$set': update})
            return result.modified_count
        except errors.PyMongoError as e:
            print(f"Update one failed: {e}")
            return 0

    def update_many(self, collection: str, query: Dict[str, Any], update: Dict[str, Any]) -> int:
        """Update multiple documents with error handling"""
        try:
            result = self.get_collection(collection).update_many(query, {'$set': update})
            return result.modified_count
        except errors.PyMongoError as e:
            print(f"Update many failed: {e}")
            return 0

    def delete_one(self, collection: str, query: Dict[str, Any]) -> int:
        """Delete a single document with error handling"""
        try:
            result = self.get_collection(collection).delete_one(query)
            return result.deleted_count
        except errors.PyMongoError as e:
            print(f"Delete one failed: {e}")
            return 0

    def delete_many(self, collection: str, query: Dict[str, Any]) -> int:
        """Delete multiple documents with error handling"""
        try:
            result = self.get_collection(collection).delete_many(query)
            return result.deleted_count
        except errors.PyMongoError as e:
            print(f"Delete many failed: {e}")
            return 0

    def count_documents(self, collection: str, query: Dict[str, Any]) -> int:
        """Count documents with error handling"""
        try:
            return self.get_collection(collection).count_documents(query)
        except errors.PyMongoError as e:
            print(f"Count documents failed: {e}")
            return 0

    def bulk_write(self, collection: str, operations: List[Union[UpdateOne, InsertOne, DeleteOne, DeleteMany]]) -> Any:
        """
        Perform a bulk write operation with error handling.
        
        Args:
            collection (str): The name of the collection.
            operations (List[Union[UpdateOne, InsertOne, DeleteOne, DeleteMany]]): 
                A list of bulk operations to perform.
        
        Returns:
            Any: The result of the bulk write operation.
        """
        try:
            result = self.get_collection(collection).bulk_write(operations, ordered=False)
            return result
        except errors.BulkWriteError as e:
            print(f"Bulk write failed: {e.details}")
            return None
        except errors.PyMongoError as e:
            print(f"Bulk write operation failed: {e}")
            return None

    def close_connection(self):
        """Close the MongoDB connection"""
        self.client.close()

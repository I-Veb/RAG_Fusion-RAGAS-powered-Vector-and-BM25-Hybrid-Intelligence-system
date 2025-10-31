import redis
from config.settings import settings
import json

class RedisCache:
    def __init__(self):
        self.client = redis.Redis.from_url(settings.REDIS_URL)
    
    def get(self, key: str):
        val = self.client.get(key)
        return json.loads(val) if val else None
    
    def set(self, key: str, value, ttl=3600):
        self.client.setex(key, ttl, json.dumps(value))
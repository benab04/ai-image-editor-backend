import sqlite3
import json
import os
import time
import uuid
import logging
from threading import Lock
from typing import Dict, Optional, Any

# Assuming PipelineState is defined elsewhere in your project
# If not, you can remove the type hint or import it correctly
try:
    from app.poster.pipeline.state import PipelineState
except ImportError:
    PipelineState = Any

logger = logging.getLogger(__name__)

class SessionManager:
    """
    Standard SQLite Session Manager.
    Compatible with Local, AWS EC2, ECS (with EFS), and standard servers.
    """

    def __init__(self):
        # 1. Determine Database Path
        # On AWS, set this env var to your EFS mount point (e.g., /mnt/efs/poster_sessions.db)
        self.db_path = os.getenv("POSTER_DB_PATH", "poster_sessions.db")
        self._lock = Lock()
        
        self._init_db()
        logger.info(f"📂 SessionManager initialized. DB Path: {os.path.abspath(self.db_path)}")

    def _init_db(self):
        """Initialize SQLite database schema."""
        try:
            # Ensure directory exists
            db_dir = os.path.dirname(os.path.abspath(self.db_path))
            if db_dir and not os.path.exists(db_dir):
                os.makedirs(db_dir, exist_ok=True)

            with self._get_connection() as conn:
                cursor = conn.cursor()
                cursor.execute('''
                    CREATE TABLE IF NOT EXISTS sessions (
                        session_id TEXT PRIMARY KEY,
                        state_json TEXT NOT NULL,
                        created_at REAL NOT NULL,
                        last_accessed REAL NOT NULL
                    )
                ''')
                conn.commit()
        except Exception as e:
            logger.error(f"❌ Critical Error initializing DB at {self.db_path}: {e}")
            raise

    def _get_connection(self):
        """Helper to get a DB connection."""
        return sqlite3.connect(self.db_path, check_same_thread=False)

    def create_session(self, state: PipelineState) -> str:
        try:
            session_id = str(uuid.uuid4())
            current_time = time.time()
            
            # Serialize state object to dict
            if isinstance(state, dict):
                state_dict = state
            elif hasattr(state, 'to_dict'):
                state_dict = state.to_dict()
            elif hasattr(state, '__dict__'):
                state_dict = state.__dict__
            else:
                state_dict = dict(state)
                
            state_json = json.dumps(state_dict, default=str)
            
            with self._lock:
                with self._get_connection() as conn:
                    cursor = conn.cursor()
                    cursor.execute(
                        'INSERT INTO sessions (session_id, state_json, created_at, last_accessed) VALUES (?, ?, ?, ?)', 
                        (session_id, state_json, current_time, current_time)
                    )
                    conn.commit()
                
            logger.info(f"✅ Created session: {session_id}")
            return session_id
        except Exception as e:
            logger.error(f"❌ Error creating session: {e}", exc_info=True)
            raise RuntimeError(f"Failed to create session: {e}") from e

    def get_session(self, session_id: str) -> Optional[dict]:
        try:
            with self._lock:
                with self._get_connection() as conn:
                    cursor = conn.cursor()
                    cursor.execute('SELECT state_json FROM sessions WHERE session_id = ?', (session_id,))
                    row = cursor.fetchone()
                
                if row:
                    state_dict = json.loads(row[0])
                    return state_dict
                else:
                    logger.warning(f"⚠️ Session not found: {session_id}")
                    return None
        except Exception as e:
            logger.error(f"❌ Error retrieving session {session_id}: {e}", exc_info=True)
            return None

    def update_session(self, session_id: str, updates: Dict) -> bool:
        try:
            with self._lock:
                with self._get_connection() as conn:
                    cursor = conn.cursor()
                    
                    # 1. Read existing
                    cursor.execute('SELECT state_json FROM sessions WHERE session_id = ?', (session_id,))
                    row = cursor.fetchone()
                    if not row:
                        return False
                    
                    # 2. Merge updates
                    state_dict = json.loads(row[0])
                    state_dict.update(updates)
                    state_json = json.dumps(state_dict, default=str)
                    
                    # 3. Write back
                    cursor.execute(
                        'UPDATE sessions SET state_json = ?, last_accessed = ? WHERE session_id = ?', 
                        (state_json, time.time(), session_id)
                    )
                    conn.commit()
                
                return True
        except Exception as e:
            logger.error(f"❌ Error updating session {session_id}: {e}")
            return False

    def delete_session(self, session_id: str) -> bool:
        try:
            with self._lock:
                with self._get_connection() as conn:
                    cursor = conn.cursor()
                    cursor.execute('DELETE FROM sessions WHERE session_id = ?', (session_id,))
                    deleted = cursor.rowcount > 0
                    conn.commit()
                return deleted
        except Exception as e:
            logger.error(f"❌ Error deleting session {session_id}: {e}")
            return False

    def list_all_sessions(self) -> list:
        try:
            with self._get_connection() as conn:
                cursor = conn.cursor()
                cursor.execute('SELECT session_id FROM sessions')
                return [row[0] for row in cursor.fetchall()]
        except Exception as e:
            logger.error(f"❌ Error listing sessions: {e}")
            return []

    def cleanup_old_sessions(self, max_age_seconds: int = 3600) -> int:
        try:
            current_time = time.time()
            cutoff_time = current_time - max_age_seconds
            with self._lock:
                with self._get_connection() as conn:
                    cursor = conn.cursor()
                    cursor.execute('DELETE FROM sessions WHERE last_accessed < ?', (cutoff_time,))
                    deleted_count = cursor.rowcount
                    conn.commit()
                return deleted_count
        except Exception as e:
            logger.error(f"❌ Error cleaning up sessions: {e}")
            return 0

# --- Helper Functions (API Exports) ---

_session_manager = None

def get_session_manager() -> SessionManager:
    global _session_manager
    if _session_manager is None:
        _session_manager = SessionManager()
    return _session_manager

def create_session(state: PipelineState) -> str: 
    return get_session_manager().create_session(state)

def get_session(session_id: str) -> Optional[dict]: 
    return get_session_manager().get_session(session_id)

def update_session(session_id: str, updates: Dict) -> bool: 
    return get_session_manager().update_session(session_id, updates)

def delete_session(session_id: str) -> bool: 
    return get_session_manager().delete_session(session_id)

def list_all_sessions() -> list: 
    return get_session_manager().list_all_sessions()

def cleanup_old_sessions(max_age_seconds: int = 3600) -> int: 
    return get_session_manager().cleanup_old_sessions(max_age_seconds)
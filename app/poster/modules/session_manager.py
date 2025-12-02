import uuid
import time
import logging
import sqlite3
import json
import os
from typing import Dict, Optional
from threading import Lock
from dataclasses import dataclass
import socket

from app.poster.pipeline.state import PipelineState

logger = logging.getLogger(__name__)

def _debug_info() -> str:
    """Return a short debug string with process/container info."""
    return f"host={socket.gethostname()} pid={os.getpid()} db={os.path.abspath('/data/poster_sessions.db')} MODAL_ENV={os.getenv('MODAL_ENVIRONMENT', 'not_set')}"

class SessionManager:
    """Persistent session manager using SQLite in Modal volume"""

    def __init__(self, db_path: str = "/data/poster_sessions.db"):
        self.db_path = db_path
        self._lock = Lock()
        print(f"[INIT] SessionManager init {_debug_info()}")
        self._init_db()
        logger.info(f"📂 SessionManager initialized with database: {db_path}")

    def _init_db(self):
        """Initialize SQLite database"""
        self._reload_volume()
        
        os.makedirs(os.path.dirname(self.db_path), exist_ok=True)
        conn = sqlite3.connect(self.db_path)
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
        conn.close()
        logger.info(f"✅ Database initialized at {self.db_path}")

    def _reload_volume(self):
        """Force a refresh of the Modal Volume."""
        if not os.getenv("MODAL_ENVIRONMENT"):
            return
        try:
            import modal
            volume = modal.Volume.from_name("poster-storage")
            volume.reload()
        except Exception as e:
            logger.warning(f"Could not reload volume: {e}")

    def _commit_volume(self):
        """Push local changes to the Modal Volume."""
        if not os.getenv("MODAL_ENVIRONMENT"):
            return
        try:
            import modal
            volume = modal.Volume.from_name("poster-storage")
            volume.commit()
            print(f"[COMMIT] ✅ Volume committed")
        except Exception as e:
            logger.error(f"Could not commit volume: {e}")

    def create_session(self, state: PipelineState) -> str:
        try:
            self._reload_volume()
            print(f"[CREATE] Start {_debug_info()}")
            session_id = str(uuid.uuid4())
            current_time = time.time()
            
            if isinstance(state, dict): state_dict = state
            elif hasattr(state, 'to_dict'): state_dict = state.to_dict()
            elif hasattr(state, '__dict__'): state_dict = state.__dict__
            else: state_dict = dict(state)
                
            state_json = json.dumps(state_dict, default=str)
            
            with self._lock:
                conn = sqlite3.connect(self.db_path)
                cursor = conn.cursor()
                cursor.execute('INSERT INTO sessions (session_id, state_json, created_at, last_accessed) VALUES (?, ?, ?, ?)', 
                             (session_id, state_json, current_time, current_time))
                conn.commit()
                conn.close()
                
            logger.info(f"✅ Created session: {session_id}")
            self._commit_volume()
            return session_id
        except Exception as e:
            logger.error(f"❌ Error creating session: {e}", exc_info=True)
            raise RuntimeError(f"Failed to create session: {e}") from e

    def get_session(self, session_id: str) -> Optional[dict]:
        self._reload_volume()
        print(f"[GET] Looking for session in DB: {session_id} ({_debug_info()})")
        try:
            with self._lock:
                conn = sqlite3.connect(self.db_path)
                cursor = conn.cursor()
                cursor.execute('SELECT state_json FROM sessions WHERE session_id = ?', (session_id,))
                row = cursor.fetchone()
                conn.close()
                
                if row:
                    state_dict = json.loads(row[0])
                    logger.info(f"✅ Retrieved session: {session_id}")
                    return state_dict
                else:
                    logger.warning(f"⚠️ Session not found: {session_id}")
                    return None
        except Exception as e:
            logger.error(f"❌ Error retrieving session {session_id}: {e}", exc_info=True)
            return None

    def update_session(self, session_id: str, updates: Dict) -> bool:
        self._reload_volume()
        print(f"[UPDATE] Attempting update for {session_id} ({_debug_info()})")
        try:
            with self._lock:
                conn = sqlite3.connect(self.db_path)
                cursor = conn.cursor()
                cursor.execute('SELECT state_json FROM sessions WHERE session_id = ?', (session_id,))
                row = cursor.fetchone()
                if not row:
                    conn.close()
                    return False
                
                state_dict = json.loads(row[0])
                state_dict.update(updates)
                state_json = json.dumps(state_dict, default=str)
                
                cursor.execute('UPDATE sessions SET state_json = ?, last_accessed = ? WHERE session_id = ?', 
                             (state_json, time.time(), session_id))
                conn.commit()
                conn.close()
                
                logger.info(f"✅ Updated session: {session_id}")
                self._commit_volume()
                return True
        except Exception as e:
            logger.error(f"❌ Error updating session {session_id}: {e}")
            return False

    def delete_session(self, session_id: str) -> bool:
        self._reload_volume()
        try:
            with self._lock:
                conn = sqlite3.connect(self.db_path)
                cursor = conn.cursor()
                cursor.execute('DELETE FROM sessions WHERE session_id = ?', (session_id,))
                deleted = cursor.rowcount > 0
                conn.commit()
                conn.close()
                if deleted: self._commit_volume()
                return deleted
        except Exception as e:
            logger.error(f"❌ Error deleting session {session_id}: {e}")
            return False

    def list_all_sessions(self) -> list:
        self._reload_volume()
        try:
            conn = sqlite3.connect(self.db_path)
            cursor = conn.cursor()
            cursor.execute('SELECT session_id FROM sessions')
            sessions = [row[0] for row in cursor.fetchall()]
            conn.close()
            return sessions
        except Exception as e:
            logger.error(f"❌ Error listing sessions: {e}")
            return []

    def cleanup_old_sessions(self, max_age_seconds: int = 3600) -> int:
        self._reload_volume()
        try:
            current_time = time.time()
            cutoff_time = current_time - max_age_seconds
            with self._lock:
                conn = sqlite3.connect(self.db_path)
                cursor = conn.cursor()
                cursor.execute('DELETE FROM sessions WHERE last_accessed < ?', (cutoff_time,))
                deleted_count = cursor.rowcount
                conn.commit()
                conn.close()
                if deleted_count > 0: self._commit_volume()
                return deleted_count
        except Exception as e:
            logger.error(f"❌ Error cleaning up sessions: {e}")
            return 0

_session_manager = None
def get_session_manager() -> SessionManager:
    global _session_manager
    if _session_manager is None:
        _session_manager = SessionManager()
    return _session_manager

def create_session(state: PipelineState) -> str: return get_session_manager().create_session(state)
def get_session(session_id: str) -> Optional[dict]: return get_session_manager().get_session(session_id)
def update_session(session_id: str, updates: Dict) -> bool: return get_session_manager().update_session(session_id, updates)
def delete_session(session_id: str) -> bool: return get_session_manager().delete_session(session_id)
def list_all_sessions() -> list: return get_session_manager().list_all_sessions()
def cleanup_old_sessions(max_age_seconds: int = 3600) -> int: return get_session_manager().cleanup_old_sessions(max_age_seconds)
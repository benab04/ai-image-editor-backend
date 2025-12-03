import uuid
import time
import logging
from typing import Dict, Optional, Tuple
from threading import Lock
from dataclasses import dataclass

from app.poster.pipeline.state import PipelineState

logger = logging.getLogger(__name__)


@dataclass
class SessionData:
    state: PipelineState
    created_at: float
    last_accessed: float


_sessions: Dict[str, SessionData] = {}
_session_lock = Lock()


def create_session(state: PipelineState) -> str:
    try:
        session_id = str(uuid.uuid4())
        current_time = time.time()
        
        # Deep copy the state to ensure all nested data is properly copied
        import copy
        state_copy = copy.deepcopy(state)
        
        with _session_lock:
            _sessions[session_id] = SessionData(
                state=state_copy,
                created_at=current_time,
                last_accessed=current_time
            )
        
        # Verify session was stored
        if session_id not in _sessions:
            logger.error(f"CRITICAL: Session {session_id} was not stored in dictionary!")
            raise RuntimeError(f"Session storage failed for {session_id}")
        
        logger.info(f"Created session: {session_id} at {current_time} (total sessions: {len(_sessions)})")
        print(f"📦 Created session: {session_id} (total: {len(_sessions)})")
        return session_id
    except Exception as e:
        logger.error(f"Error creating session: {e}", exc_info=True)
        raise RuntimeError(f"Failed to create session: {e}") from e


def get_session(session_id: str) -> Optional[PipelineState]:
    try:
        with _session_lock:
            session_data = _sessions.get(session_id)
            if session_data:
                session_data.last_accessed = time.time()
                # Deep copy to ensure nested data is properly copied
                import copy
                logger.info(f"Retrieved session: {session_id} (total sessions: {len(_sessions)})")
                return copy.deepcopy(session_data.state)
            else:
                available = list(_sessions.keys())
                logger.warning(f"Session not found: {session_id}. Available sessions: {available}")
                print(f"⚠️ Session {session_id} not found. Available: {available}")
                return None
    except Exception as e:
        logger.error(f"Error retrieving session {session_id}: {e}", exc_info=True)
        return None


def update_session(session_id: str, updates: Dict) -> bool:
    try:
        with _session_lock:
            session_data = _sessions.get(session_id)
            if not session_data:
                logger.warning(f"Session not found for update: {session_id}")
                return False
            
            session_data.state.update(updates)
            session_data.last_accessed = time.time()
            logger.info(f"Updated session: {session_id} with fields: {list(updates.keys())}")
            return True
    except Exception as e:
        logger.error(f"Error updating session {session_id}: {e}")
        return False


def delete_session(session_id: str) -> bool:
    try:
        with _session_lock:
            if session_id in _sessions:
                del _sessions[session_id]
                logger.info(f"Deleted session: {session_id}")
                return True
            else:
                logger.warning(f"Session not found for deletion: {session_id}")
                return False
    except Exception as e:
        logger.error(f"Error deleting session {session_id}: {e}")
        return False


def list_all_sessions() -> list:
    """List all active session IDs (for debugging)."""
    try:
        with _session_lock:
            return list(_sessions.keys())
    except Exception as e:
        logger.error(f"Error listing sessions: {e}")
        return []


def cleanup_old_sessions(max_age_seconds: int = 3600) -> int:
    try:
        current_time = time.time()
        sessions_to_delete = []
        
        with _session_lock:
            for session_id, session_data in _sessions.items():
                age = current_time - session_data.last_accessed
                if age > max_age_seconds:
                    created_age = current_time - session_data.created_at
                    sessions_to_delete.append((session_id, created_age))
            
            for session_id, created_age in sessions_to_delete:
                del _sessions[session_id]
                logger.info(f"Cleaned up old session: {session_id} (age: {created_age:.1f}s)")
        
        if sessions_to_delete:
            logger.info(f"Cleaned up {len(sessions_to_delete)} old session(s)")
        
        return len(sessions_to_delete)
        
    except Exception as e:
        logger.error(f"Error cleaning up old sessions: {e}")
        return 0
// Custom hook for WebSocket connection to FastAPI backend
import { useState, useEffect, useRef, useCallback } from 'react';

const useWebSocket = (url) => {
  const [data, setData] = useState(null);
  const [connected, setConnected] = useState(false);
  const wsRef = useRef(null);

  // TODO: implement connect/disconnect/send logic
  return { data, connected };
};

export default useWebSocket;

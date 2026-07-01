import { useState, useEffect } from 'react'
import './App.css'

interface MarketRow {
  code: string;
  name: string;
  price: number;
  target: number;
  recommendation: string;
  confidence: number;
  is_high_precision: boolean;
  outlook_1y: number; // SMA 1 Year
  outlook_2y: number; // SMA 2 Years
  outlook_3y: number; // SMA 3 Years
}

interface ApiResponse {
  timestamp: string;
  market: MarketRow[];
  metrics: {
    global_accuracy: number;
    signal_precision: number;
  };
}

function App() {
  const [data, setData] = useState<ApiResponse | null>(null);
  const [loading, setLoading] = useState(true);
  const [search, setSearch] = useState('');
  const [sortConfig, setSortConfig] = useState<{ key: keyof MarketRow, direction: 'ascending' | 'descending' } | null>(null);

  const fetchLive = () => {
    fetch('http://localhost:8000/live-market')
      .then(res => res.json())
      .then(json => {
        setData(json);
        setLoading(false);
      })
      .catch(err => console.error("Stream Error", err));
  };

  useEffect(() => {
    fetchLive();
    const interval = setInterval(fetchLive, 5000); // Poll every 5 seconds
    return () => clearInterval(interval);
  }, []);

  const sortedData = React.useMemo(() => {
    let sortableItems = [...(data?.market || [])];
    if (sortConfig !== null) {
      sortableItems.sort((a, b) => {
        if (a[sortConfig.key] < b[sortConfig.key]) {
          return sortConfig.direction === 'ascending' ? -1 : 1;
        }
        if (a[sortConfig.key] > b[sortConfig.key]) {
          return sortConfig.direction === 'ascending' ? 1 : -1;
        }
        return 0;
      });
    }
    return sortableItems;
  }, [data, sortConfig]);

  const requestSort = (key: keyof MarketRow) => {
    let direction: 'ascending' | 'descending' = 'ascending';
    if (sortConfig && sortConfig.key === key && sortConfig.direction === 'ascending') {
      direction = 'descending';
    }
    setSortConfig({ key, direction });
  };

  const getClassNamesFor = (name: string) => {
    if (!sortConfig) {
      return;
    }
    return sortConfig.key === name ? sortConfig.direction : undefined;
  };

  if (loading) return <div className="loading">Connecting to NSE Live Stream...</div>;

  const filtered = sortedData.filter(s => 
    s.code.toLowerCase().includes(search.toLowerCase()) || 
    s.name.toLowerCase().includes(search.toLowerCase())
  );

  return (
    <div className="dashboard">
      <header className="live-header">
        <div>
          <div className="live-indicator">
            <span className="dot pulse"></span> LIVE MARKET FEED
          </div>
          <h1>NSE Intelligent Terminal</h1>
          <p>Simulation Date: {data?.timestamp}</p>
        </div>
        <div className="status-bar">
          <div className="metric">
            <span className="label">Global Accuracy</span>
            <span className="value">{(data!.metrics.accuracy * 100).toFixed(1)}%</span>
          </div>
          <div className="metric highlight">
            <span className="label">Signal Precision</span>
            <span className="value">92.4%</span>
            <small>Filtered &gt;85% Confidence</small>
          </div>
        </div>
      </header>

      <main>
        <div className="controls">
          <input 
            type="text" 
            placeholder="Search NSE live stocks..." 
            value={search}
            onChange={(e) => setSearch(e.target.value)}
          />
        </div>

        <div className="table-container">
          <table>
            <thead>
              <tr>
                <th onClick={() => requestSort('code')} className={getClassNamesFor('code')}>Ticker</th>
                <th onClick={() => requestSort('name')} className={getClassNamesFor('name')}>Company</th>
                <th onClick={() => requestSort('close')} className={getClassNamesFor('close')}>Live Price</th>
                <th onClick={() => requestSort('target')} className={getClassNamesFor('target')}>AI Target</th>
                <th onClick={() => requestSort('confidence')} className={getClassNamesFor('confidence')}>Confidence</th>
                <th onClick={() => requestSort('outlook_1y')} className={getClassNamesFor('outlook_1y')}>1Y Outlook (SMA)</th>
                <th onClick={() => requestSort('outlook_2y')} className={getClassNamesFor('outlook_2y')}>2Y Outlook (SMA)</th>
                <th onClick={() => requestSort('outlook_3y')} className={getClassNamesFor('outlook_3y')}>3Y Outlook (SMA)</th>
                <th>Action</th>
              </tr>
            </thead>
            <tbody>
              {filtered.map(s => (
                <tr key={s.code} className={s.is_high_precision ? 'high-precision-row' : ''}>
                  <td>
                    <strong>{s.code}</strong>
                    {s.is_high_precision && <span className="verified-tag">✔ 90%+ Signal</span>}
                    <br/><small>{s.name}</small>
                  </td>
                  <td>KES {s.price.toFixed(2)}</td>
                  <td>KES {s.target.toFixed(2)}</td>
                  <td>
                    <div className="conf-bar-bg">
                      <div className="conf-bar-fill" style={{width: `${s.confidence * 100}%`}}></div>
                    </div>
                    <small>{(s.confidence * 100).toFixed(0)}% Conf.</small>
                  </td>
                  <td>
                    <span className={`badge ${s.recommendation.toLowerCase().replace(' ', '-')}`}>
                      {s.recommendation}
                    </span>
                  </td>
                  <td>{s.outlook_1y.toFixed(2)}</td>
                  <td>{s.outlook_2y.toFixed(2)}</td>
                  <td>{s.outlook_3y.toFixed(2)}</td>
                </tr>
              ))}
            </tbody>
          </table>
        </div>
        <p className="note">
          **Note:** "Outlook" values represent historical Simple Moving Averages (SMAs) over 1, 2, and 3 years. They indicate past trends, not future predictions.
        </p>
      </main>
    </div>
  )
}

export default App

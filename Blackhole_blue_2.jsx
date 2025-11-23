import React, { useState, useEffect, useRef, useMemo } from 'react';
import { 
  LineChart, Line, XAxis, YAxis, CartesianGrid, Tooltip, ResponsiveContainer, 
  AreaChart, Area, BarChart, Bar, Legend, ComposedChart, Scatter, ReferenceLine, Label,
  Radar, RadarChart, PolarGrid, PolarAngleAxis, PolarRadiusAxis
} from 'recharts';
import { 
  Info, Settings, BookOpen, Activity, Thermometer, Weight, Maximize, Clock, 
  Play, Pause, RotateCcw, Camera, Zap, Layers, Wind, GitCompare, 
  TrendingUp, MoveHorizontal, Sigma, Hexagon, ScatterChart, ArrowRightLeft
} from 'lucide-react';

// --- MATH HELPER COMPONENTS ---
const MathFraction = ({ top, bottom }) => (
  <div className="inline-flex flex-col items-center align-middle mx-1 text-lg font-serif">
    <span className="border-b border-slate-400 px-1 pb-0.5">{top}</span>
    <span className="pt-0.5">{bottom}</span>
  </div>
);

const MathSymbol = ({ children }) => <span className="font-serif italic">{children}</span>;

// --- PHYSICS CONSTANTS & ENGINE ---
const G = 6.67430e-11; 
const c = 299792458;   
const h_bar = 1.0545718e-34; 
const k_b = 1.380649e-23; 
const M_sun = 1.989e30; 

const formatSci = (num, decimals = 2) => {
  if (!num && num !== 0) return "0";
  if (num === 0) return "0";
  if (Math.abs(num) < 0.01 || Math.abs(num) > 1000000) {
    return num.toExponential(decimals);
  }
  return num.toLocaleString(undefined, { maximumFractionDigits: decimals });
};

// Advanced Physics Calculation (Schwarzschild + Kerr approximation)
const calculateBlackHoleProperties = (massSolar, spinParam = 0) => {
  const massKg = massSolar * M_sun;
  
  // Schwarzschild Radius (Static Limit)
  const rs = (2 * G * massKg) / Math.pow(c, 2);
  
  // Kerr Event Horizon Radius
  const gravitationalRadius = (G * massKg) / Math.pow(c, 2);
  const kerrHorizon = gravitationalRadius + Math.sqrt(Math.max(0, Math.pow(gravitationalRadius, 2) - Math.pow(spinParam * gravitationalRadius, 2)));
  
  // ISCO (Innermost Stable Circular Orbit)
  const iscoFactor = 6 - (5 * spinParam); 
  const iscoRadius = iscoFactor * gravitationalRadius;

  // Temperature (Hawking)
  const temp = (h_bar * Math.pow(c, 3)) / (8 * Math.PI * G * massKg * k_b);
  
  // Lifetime (approx)
  const lifetimeYears = 2.1e67 * Math.pow(massSolar, 3);
  
  // Tidal Force at Horizon (approx across 2m object)
  const tidalForce = (2 * G * massKg * 2) / Math.pow(kerrHorizon, 3);

  return {
    massKg,
    rs,
    kerrHorizon,
    iscoRadius,
    temp,
    lifetimeYears,
    tidalForce,
    spinParam
  };
};

// --- SHADER CODE ---
const vertexShader = `
  varying vec2 vUv;
  void main() {
    vUv = uv;
    gl_Position = projectionMatrix * modelViewMatrix * vec4(position, 1.0);
  }
`;

const fragmentShader = `
  precision highp float;

  uniform float iTime;
  uniform vec2 iResolution;
  uniform vec3 iCameraPos;
  uniform vec3 iCameraDir;
  uniform vec3 iCameraUp;
  uniform vec3 iCameraRight;
  
  uniform float uMassFactor;
  uniform float uSpin; 
  uniform float uLensingStrength;
  uniform float uDiskDensity;
  uniform float uJetsIntensity; 

  varying vec2 vUv;

  float hash(float n) { return fract(sin(n) * 43758.5453123); }
  float noise(vec3 x) {
      vec3 p = floor(x);
      vec3 f = fract(x);
      f = f * f * (3.0 - 2.0 * f);
      float n = p.x + p.y * 57.0 + 113.0 * p.z;
      return mix(mix(mix(hash(n + 0.0), hash(n + 1.0), f.x),
                      mix(hash(n + 57.0), hash(n + 58.0), f.x), f.y),
                  mix(mix(hash(n + 113.0), hash(n + 114.0), f.x),
                      mix(hash(n + 170.0), hash(n + 171.0), f.x), f.y), f.z);
  }
  float fbm(vec3 p) {
      float f = 0.0;
      f += 0.500 * noise(p); p *= 2.02;
      f += 0.250 * noise(p); p *= 2.03;
      f += 0.125 * noise(p); 
      return f;
  }
  mat2 rot2D(float angle) {
      float s = sin(angle);
      float c = cos(angle);
      return mat2(c, -s, s, c);
  }

  vec3 blackbody(float Temp) {
      vec3 col = vec3(255.0);
      col.x = 56100000. * pow(Temp,(-3. / 2.)) + 148.;
      col.y = 100.04 * log(Temp) - 623.6;
      col.z = 194.18 * log(Temp) - 1448.6;
      col = clamp(col, 0.0, 255.0)/255.0;
      if (Temp < 1000.0) col *= Temp/1000.0;
      return col;
  }

  void main() {
      vec2 uv = vUv * 2.0 - 1.0;
      uv.x *= iResolution.x / iResolution.y;

      vec3 ro = iCameraPos;
      vec3 rd = normalize(uv.x * iCameraRight + uv.y * iCameraUp + 1.8 * iCameraDir);

      vec3 col = vec3(0.0);
      vec3 p = ro;
      vec3 dir = rd;
      
      float accumDensity = 0.0;
      vec3 accumColor = vec3(0.0);
      
      float BH_RADIUS = 1.0; 
      float ISCO = 2.6 - (uSpin * 1.2); 
      float DISK_INNER = ISCO; 
      float DISK_OUTER = 8.0;
      float DISK_HEIGHT = 0.08 + (uDiskDensity * 0.05);

      int MAX_STEPS = 70; 
      float stepSize = 0.1;
      float t = 0.0;

      for(int i=0; i<MAX_STEPS; i++) {
          float r = length(p);
          
          float gravity = (0.2 * uLensingStrength) / (r * r + 0.1);
          vec3 toCenter = normalize(-p);
          dir = normalize(dir + toCenter * gravity * stepSize);
          
          if(r < BH_RADIUS) {
              accumDensity = 1.0;
              break;
          }

          if (uJetsIntensity > 0.01) {
             float coneDist = length(p.xz);
             float coneWidth = abs(p.y) * 0.15; 
             if (coneDist < coneWidth && abs(p.y) > BH_RADIUS * 1.2) {
                 float jetNoise = fbm(vec3(p.x*10.0, p.y*2.0 - iTime*10.0, p.z*10.0));
                 float jetDensity = smoothstep(coneWidth, 0.0, coneDist) * jetNoise;
                 jetDensity *= exp(-abs(p.y)*0.2);
                 vec3 jetColor = vec3(0.4, 0.6, 1.0) * 2.0; 
                 accumColor += jetColor * jetDensity * uJetsIntensity * 0.1;
                 accumDensity += jetDensity * 0.05 * uJetsIntensity;
             }
          }

          float distToPlane = abs(p.y);
          if(distToPlane < DISK_HEIGHT * 1.5 && r > DISK_INNER && r < DISK_OUTER) {
              float speed = (8.0 / sqrt(r)) * (1.0 + uSpin * 2.0); 
              float rotAngle = iTime * speed * 0.4; 
              
              vec2 rotatedXZ = rot2D(rotAngle) * p.xz;
              vec3 noisePos = vec3(rotatedXZ.x * 2.0, rotatedXZ.y * 2.0, p.y * 12.0);
              noisePos.xy += length(p.xz) - iTime * 2.0; 

              float gas = fbm(noisePos);
              gas = smoothstep(0.35, 0.8, gas); 
              
              float structure = smoothstep(DISK_INNER, DISK_INNER+0.4, r) * smoothstep(DISK_OUTER, DISK_OUTER-1.5, r);
              float vert = smoothstep(DISK_HEIGHT, 0.0, distToPlane);
              float density = gas * structure * vert * uDiskDensity;
              
              if(density > 0.01) {
                  vec3 vel = normalize(vec3(-p.z, 0.0, p.x));
                  float doppler = dot(vel, dir);
                  float beaming = pow(1.0 + doppler * 0.55, 3.5); 
                  
                  float baseTemp = mix(7000.0, 1200.0, (r - DISK_INNER)/(DISK_OUTER - DISK_INNER));
                  if (uSpin > 0.5) baseTemp *= 1.5; 
                  
                  vec3 emit = blackbody(baseTemp * (1.0 + doppler * 0.2));
                  emit *= vec3(1.2, 0.9, 0.6); 
                  
                  float alpha = density * 0.4 * stepSize; 
                  accumColor += emit * beaming * alpha * (1.0 - accumDensity);
                  accumDensity += alpha;
              }
          }
          
          if(accumDensity >= 0.99) break;

          float dHole = r - BH_RADIUS;
          float dPlane = max(0.0, distToPlane - DISK_HEIGHT);
          stepSize = max(0.05, min(dHole, dPlane) * 0.4); 
          
          p += dir * stepSize;
          t += stepSize;
          if(t > 25.0) break; 
      }
      
      if(accumDensity < 1.0) {
          float stars = pow(hash(dot(dir, vec3(12.9898,78.233, 45.543))), 3500.0) * 30.0;
          accumColor += vec3(stars) * (1.0 - accumDensity);
      }
      
      vec3 finalCol = accumColor / (accumColor + vec3(1.0)); 
      finalCol = pow(finalCol, vec3(1.0/2.2));
      gl_FragColor = vec4(finalCol, 1.0);
  }
`;

// --- COMPONENTS ---

const TabButton = ({ active, id, label, icon: Icon, onClick }) => (
  <button
    onClick={() => onClick(id)}
    className={`flex items-center gap-2 px-3 py-2 rounded-lg transition-all duration-200 text-sm font-medium ${
      active === id 
        ? 'bg-cyan-500/20 text-cyan-400 border border-cyan-500/50' 
        : 'text-slate-400 hover:text-slate-200 hover:bg-slate-800'
    }`}
  >
    <Icon size={16} />
    <span className="hidden sm:inline">{label}</span>
  </button>
);

const EquationBlock = ({ title, formulaNode, description, variables }) => (
  <div className="mb-6 p-5 bg-slate-900/80 rounded-xl border-l-4 border-cyan-600 shadow-lg">
    <h3 className="text-lg font-bold text-slate-100 mb-3 flex items-center gap-2">
        <Activity size={18} className="text-cyan-500"/> {title}
    </h3>
    <div className="bg-black/60 p-4 rounded-lg text-center mb-4 text-cyan-100 text-xl overflow-x-auto border border-slate-800">
      {formulaNode}
    </div>
    <p className="text-slate-300 text-sm mb-3 leading-relaxed">{description}</p>
    {variables && (
        <div className="grid grid-cols-1 sm:grid-cols-2 gap-x-4 gap-y-1 text-xs text-slate-500 border-t border-slate-800 pt-3">
        {variables.map((v, i) => (
            <div key={i} className="flex items-baseline gap-1">
                <span className="font-bold text-cyan-400 font-serif italic">{v.sym}</span>
                <span className="text-slate-500">=</span>
                <span className="text-slate-400">{v.desc}</span>
            </div>
        ))}
        </div>
    )}
  </div>
);

// --- THREE.JS VISUALIZER ---
const BlackHoleVisualizer = ({ massSolar, spin, lensing, density, jets, isPaused }) => {
  const containerRef = useRef(null);
  const materialRef = useRef(null);
  const requestRef = useRef(null);
  const timeRef = useRef(0);

  useEffect(() => {
    if (!window.THREE) {
      const script = document.createElement('script');
      script.src = "https://cdnjs.cloudflare.com/ajax/libs/three.js/r128/three.min.js";
      script.async = true;
      script.onload = initScene;
      document.body.appendChild(script);
    } else {
      initScene();
    }

    function initScene() {
        if (!containerRef.current) return;
        const THREE = window.THREE;
        
        while (containerRef.current.firstChild) containerRef.current.removeChild(containerRef.current.firstChild);

        const width = containerRef.current.clientWidth;
        const height = containerRef.current.clientHeight;

        const scene = new THREE.Scene();
        const camera = new THREE.OrthographicCamera(-1, 1, 1, -1, 0, 1);
        const renderer = new THREE.WebGLRenderer({ antialias: false, powerPreference: "high-performance" });
        
        renderer.setSize(width, height);
        renderer.setPixelRatio(Math.min(window.devicePixelRatio, 1.5));
        containerRef.current.appendChild(renderer.domElement);

        const material = new THREE.ShaderMaterial({
            uniforms: {
                iTime: { value: 0 },
                iResolution: { value: new THREE.Vector2(width, height) },
                iCameraPos: { value: new THREE.Vector3() },
                iCameraDir: { value: new THREE.Vector3() },
                iCameraUp: { value: new THREE.Vector3() },
                iCameraRight: { value: new THREE.Vector3() },
                uMassFactor: { value: 1.0 },
                uSpin: { value: 0.0 },
                uLensingStrength: { value: 1.0 },
                uDiskDensity: { value: 1.0 },
                uJetsIntensity: { value: 0.0 }
            },
            vertexShader: vertexShader,
            fragmentShader: fragmentShader,
        });

        scene.add(new THREE.Mesh(new THREE.PlaneGeometry(2, 2), material));
        materialRef.current = material;

        let camAngle = { theta: 2.5, phi: 1.4 }; 
        let r = 12.0;
        let isDragging = false;
        let lastMouse = { x: 0, y: 0 };

        const updateCam = () => {
            const x = r * Math.sin(camAngle.phi) * Math.cos(camAngle.theta);
            const y = r * Math.cos(camAngle.phi);
            const z = r * Math.sin(camAngle.phi) * Math.sin(camAngle.theta);
            
            const pos = new THREE.Vector3(x, y, z);
            const lookAt = new THREE.Vector3(0, 0, 0);
            
            const fwd = new THREE.Vector3().subVectors(lookAt, pos).normalize();
            const up = new THREE.Vector3(0, 1, 0);
            const right = new THREE.Vector3().crossVectors(fwd, up).normalize();
            const realUp = new THREE.Vector3().crossVectors(right, fwd).normalize();
            
            material.uniforms.iCameraPos.value.copy(pos);
            material.uniforms.iCameraDir.value.copy(fwd);
            material.uniforms.iCameraUp.value.copy(realUp);
            material.uniforms.iCameraRight.value.copy(right);
        };

        const handleMove = (x, y) => {
            if (isDragging) {
                const dx = x - lastMouse.x;
                const dy = y - lastMouse.y;
                camAngle.theta -= dx * 0.005;
                camAngle.phi -= dy * 0.005;
                camAngle.phi = Math.max(0.01, Math.min(Math.PI - 0.01, camAngle.phi));
                lastMouse = { x, y };
            }
        };

        const canvas = renderer.domElement;
        canvas.addEventListener('mousedown', e => { isDragging = true; lastMouse = { x: e.clientX, y: e.clientY }; });
        window.addEventListener('mouseup', () => isDragging = false);
        window.addEventListener('mousemove', e => handleMove(e.clientX, e.clientY));
        canvas.addEventListener('touchstart', e => { isDragging = true; lastMouse = { x: e.touches[0].clientX, y: e.touches[0].clientY }; });
        window.addEventListener('touchend', () => isDragging = false);
        window.addEventListener('touchmove', e => handleMove(e.touches[0].clientX, e.touches[0].clientY));

        let lastTime = Date.now();
        const animate = () => {
            if (!materialRef.current) return;
            
            const now = Date.now();
            const dt = (now - lastTime) * 0.001;
            lastTime = now;

            if (!isPaused) {
                timeRef.current += dt;
                if(!isDragging) camAngle.theta += 0.002;
            }
            
            material.uniforms.iTime.value = timeRef.current;
            updateCam();
            renderer.render(scene, camera);
            requestRef.current = requestAnimationFrame(animate);
        };
        animate();
    }

    return () => {
       cancelAnimationFrame(requestRef.current);
       materialRef.current = null;
    };
  }, []); 

  useEffect(() => {
      if (materialRef.current) {
          materialRef.current.uniforms.uSpin.value = spin;
          materialRef.current.uniforms.uLensingStrength.value = lensing;
          materialRef.current.uniforms.uDiskDensity.value = density;
          materialRef.current.uniforms.uJetsIntensity.value = jets ? 1.0 : 0.0;
          materialRef.current.uniforms.uMassFactor.value = Math.log10(massSolar);
      }
  }, [spin, lensing, density, jets, massSolar]);

  return <div ref={containerRef} className="w-full h-full rounded-xl bg-black cursor-move" />;
};

// --- MAIN APP ---

export default function BlackholePY() {
  const [massInput, setMassInput] = useState(10);
  const [activeTab, setActiveTab] = useState('controls');
  const [analysisView, setAnalysisView] = useState('single'); // 'single', 'dual', 'multi'
  const [isPaused, setIsPaused] = useState(false);
  const [graphMetric, setGraphMetric] = useState('radius'); 
  
  // Dual View Metrics
  const [dualX, setDualX] = useState('mass');
  const [dualY, setDualY] = useState('radius');

  // Advanced Physics Params
  const [spin, setSpin] = useState(0.0);
  const [lensing, setLensing] = useState(1.0);
  const [density, setDensity] = useState(1.0);
  const [jets, setJets] = useState(false);

  const [snapshots, setSnapshots] = useState([]);
  const stats = useMemo(() => calculateBlackHoleProperties(massInput, spin), [massInput, spin]);

  const SNAPSHOT_COLORS = ['#a855f7', '#10b981', '#3b82f6', '#ef4444', '#eab308'];

  useEffect(() => {
    if (!document.querySelector('script[src*="tailwindcss"]')) {
      const script = document.createElement('script');
      script.src = "https://cdn.tailwindcss.com";
      script.async = true;
      document.head.appendChild(script);
    }
  }, []);

  const handleSnapshot = () => {
      if (snapshots.length >= 5) {
          alert("Max 5 snapshots allowed.");
          return;
      }
      setSnapshots([...snapshots, {
          id: Date.now(),
          mass: massInput,
          spin: spin,
          stats: stats,
          name: `M:${formatSci(massInput)} S:${spin.toFixed(1)}`
      }]);
  };

  const removeSnapshot = (id) => {
      setSnapshots(snapshots.filter(s => s.id !== id));
  };

  // --- GRAPH DATA LOGIC ---
  
  const graphOptions = {
    mass: { label: 'Mass', unit: 'M☉', key: 'massKg', color: '#64748b', log: true, isInput: true },
    radius: { label: 'Schwarzschild Radius', unit: 'km', key: 'rs', color: '#0891b2', log: true }, 
    kerr: { label: 'Event Horizon', unit: 'km', key: 'kerrHorizon', color: '#a855f7', log: true },
    temp: { label: 'Temperature', unit: 'K', key: 'temp', color: '#f97316', log: true },
    isco: { label: 'ISCO Radius', unit: 'km', key: 'iscoRadius', color: '#10b981', log: true },
    tidal: { label: 'Tidal Force (2m)', unit: 'N', key: 'tidalForce', color: '#ef4444', log: true }
  };

  const selectedOption = graphOptions[graphMetric];

  // Helper to get value from stats obj considering units
  const getValue = (st, key) => {
      if (key === 'massKg') return st.massKg / M_sun; // return solar masses
      if (['rs', 'kerrHorizon', 'iscoRadius'].includes(key)) return st[key] / 1000; // km
      return st[key];
  };

  // 1. SINGLE VIEW: Bar Data
  const barData = useMemo(() => {
    const currentItem = { 
       name: 'Current', 
       val: getValue(stats, selectedOption.key),
       fill: selectedOption.color
    };
    const snapshotItems = snapshots.map((s, i) => ({
       name: s.name,
       val: getValue(s.stats, selectedOption.key),
       fill: SNAPSHOT_COLORS[i % SNAPSHOT_COLORS.length]
    }));
    return [currentItem, ...snapshotItems];
  }, [stats, snapshots, selectedOption]);

  // 1. SINGLE VIEW: Trend Data (vs Mass)
  const trendDataSingle = useMemo(() => {
    const data = [];
    const steps = 30;
    const minMass = massInput * 0.1;
    const maxMass = massInput * 10;
    const logMin = Math.log10(Math.max(1, minMass));
    const logMax = Math.log10(Math.max(10, maxMass));
    const stepSize = (logMax - logMin) / steps;

    for(let i=0; i<=steps; i++) {
        const m = Math.pow(10, logMin + (i * stepSize));
        const p = calculateBlackHoleProperties(m, spin);
        data.push({ mass: m, val: getValue(p, selectedOption.key) });
    }
    return data;
  }, [massInput, spin, selectedOption]);

  // 2. DUAL VIEW: Correlation Data
  // Helper to generate curve points for a specific Spin
  const generateCurveForSpin = (spinValue) => {
      const data = [];
      const steps = 40;
      // Wide Mass Range to capture full physical curve
      const minM = 1; 
      const maxM = 1e9; 
      const logMin = Math.log10(minM);
      const logMax = Math.log10(maxM);
      const stepSize = (logMax - logMin) / steps;

      for(let i=0; i<=steps; i++) {
          const m = Math.pow(10, logMin + (i * stepSize));
          const p = calculateBlackHoleProperties(m, spinValue);
          const vx = getValue(p, graphOptions[dualX].key);
          const vy = getValue(p, graphOptions[dualY].key);
          
          // Avoid bad log values
          if(vx > 0 && vy > 0) {
             data.push({ x: vx, y: vy });
          }
      }
      return data.sort((a, b) => a.x - b.x);
  };

  // Generate Current Curve
  const dualCurrentCurve = useMemo(() => generateCurveForSpin(spin), [dualX, dualY, spin]);
  
  // Generate Snapshot Curves
  const dualSnapshotCurves = useMemo(() => {
      return snapshots.map((s, i) => ({
          id: s.id,
          name: s.name,
          color: SNAPSHOT_COLORS[i % SNAPSHOT_COLORS.length],
          data: generateCurveForSpin(s.spin)
      }));
  }, [dualX, dualY, snapshots]);

  // Scatter Points for specific location
  const dualScatterData = useMemo(() => {
      return [
          { x: getValue(stats, graphOptions[dualX].key), y: getValue(stats, graphOptions[dualY].key), name: 'Current', fill: '#f97316' },
          ...snapshots.map((s, i) => ({
              x: getValue(s.stats, graphOptions[dualX].key),
              y: getValue(s.stats, graphOptions[dualY].key),
              name: s.name,
              fill: SNAPSHOT_COLORS[i % SNAPSHOT_COLORS.length]
          }))
      ];
  }, [stats, snapshots, dualX, dualY]);


  // 3. RADAR DATA
  const radarData = useMemo(() => {
    const allItems = [{ stats, spin }, ...snapshots.map(s => ({ stats: s.stats, spin: s.spin }))];
    
    const getLog = (v) => Math.log10(Math.max(1e-20, v));
    
    const ranges = {
       mass: { min: Infinity, max: -Infinity },
       radius: { min: Infinity, max: -Infinity },
       temp: { min: Infinity, max: -Infinity },
       tidal: { min: Infinity, max: -Infinity },
       spin: { min: 0, max: 1 }
    };

    allItems.forEach(item => {
       const m = getLog(item.stats.massKg);
       const r = getLog(item.stats.kerrHorizon);
       const t = getLog(item.stats.temp);
       const f = getLog(item.stats.tidalForce);
       
       if(m < ranges.mass.min) ranges.mass.min = m; if(m > ranges.mass.max) ranges.mass.max = m;
       if(r < ranges.radius.min) ranges.radius.min = r; if(r > ranges.radius.max) ranges.radius.max = r;
       if(t < ranges.temp.min) ranges.temp.min = t; if(t > ranges.temp.max) ranges.temp.max = t;
       if(f < ranges.tidal.min) ranges.tidal.min = f; if(f > ranges.tidal.max) ranges.tidal.max = f;
    });

    const pad = 1; 
    Object.keys(ranges).forEach(k => {
        if (k !== 'spin') {
            if(ranges[k].max === ranges[k].min) {
                ranges[k].max += 1; 
                ranges[k].min -= 1;
            } else {
                ranges[k].max += pad;
                ranges[k].min -= pad;
            }
        }
    });

    const normalize = (val, range) => ((val - range.min) / (range.max - range.min)) * 100;

    const categories = [
        { subject: 'Mass', fullMark: 100 },
        { subject: 'Horizon', fullMark: 100 },
        { subject: 'Temp', fullMark: 100 },
        { subject: 'Tidal', fullMark: 100 },
        { subject: 'Spin', fullMark: 100 },
    ];

    return categories.map(cat => {
        const dataPoint = { subject: cat.subject, fullMark: 100 };
        
        const addVal = (key, itemStats, itemSpin) => {
             if(cat.subject === 'Mass') return normalize(getLog(itemStats.massKg), ranges.mass);
             if(cat.subject === 'Horizon') return normalize(getLog(itemStats.kerrHorizon), ranges.radius);
             if(cat.subject === 'Temp') return normalize(getLog(itemStats.temp), ranges.temp);
             if(cat.subject === 'Tidal') return normalize(getLog(itemStats.tidalForce), ranges.tidal);
             if(cat.subject === 'Spin') return itemSpin * 100;
             return 0;
        };

        dataPoint.Current = addVal('Current', stats, spin);
        snapshots.forEach((s, i) => {
            dataPoint[`Snap${i}`] = addVal(`Snap${i}`, s.stats, s.spin);
        });

        return dataPoint;
    });

  }, [stats, snapshots, spin]);


  return (
    <div className="min-h-screen bg-slate-950 text-slate-200 font-sans selection:bg-cyan-500/30 pb-12">
      {/* -- THEMED SCROLLBAR CSS -- */}
      <style>{`
        ::-webkit-scrollbar {
          width: 10px;
          height: 10px;
        }
        ::-webkit-scrollbar-track {
          background: #020617; 
        }
        ::-webkit-scrollbar-thumb {
          background: #1e293b; 
          border-radius: 5px;
          border: 2px solid #020617;
        }
        ::-webkit-scrollbar-thumb:hover {
          background: #0891b2; 
        }
        .custom-scrollbar::-webkit-scrollbar {
          width: 6px;
        }
        /* Firefox */
        * {
          scrollbar-width: thin;
          scrollbar-color: #1e293b #020617;
        }
      `}</style>

      {/* Header */}
      <header className="border-b border-slate-800 bg-slate-900/80 backdrop-blur-md sticky top-0 z-30">
        <div className="max-w-7xl mx-auto px-4 py-3 flex items-center justify-between">
          <div className="flex items-center gap-3">
            <div className="w-10 h-10 rounded-full bg-gradient-to-tr from-black to-cyan-900 border border-cyan-500/50 flex items-center justify-center shadow-[0_0_15px_rgba(6,182,212,0.3)] animate-pulse-slow">
              <div className="w-2 h-2 bg-white rounded-full shadow-[0_0_10px_white]"></div>
            </div>
            <div>
                <h1 className="text-2xl font-bold tracking-wider leading-none">
                Blackhole<span className="text-cyan-400">PY</span>
                </h1>
                <div className="text-[10px] text-slate-500 tracking-widest uppercase">Kerr-Metric Dynamics Engine</div>
            </div>
          </div>
          <div className="hidden md:flex gap-2">
             <button onClick={() => setJets(!jets)} className={`px-3 py-1 text-xs rounded border ${jets ? 'bg-cyan-900/50 border-cyan-500 text-cyan-200' : 'bg-slate-900 border-slate-700 text-slate-500'}`}>
                 RELATIVISTIC JETS: {jets ? 'ON' : 'OFF'}
             </button>
          </div>
        </div>
      </header>

      <main className="max-w-7xl mx-auto p-4 grid grid-cols-1 lg:grid-cols-12 gap-6 mt-2">
        
        {/* LEFT: Visualizer */}
        <div className="lg:col-span-8 space-y-4">
           <div className="bg-black rounded-2xl border border-slate-800 shadow-2xl overflow-hidden relative aspect-video group ring-1 ring-slate-800/50">
                <BlackHoleVisualizer 
                    massSolar={massInput} 
                    spin={spin} 
                    lensing={lensing} 
                    density={density} 
                    jets={jets}
                    isPaused={isPaused} 
                />
                
                <div className="absolute top-4 left-4 pointer-events-none space-y-1">
                    <div className="flex items-center gap-2">
                        <span className="w-2 h-2 bg-green-500 rounded-full animate-pulse"></span>
                        <span className="text-xs font-mono text-cyan-400 bg-black/60 px-2 py-0.5 rounded border border-cyan-900/30">LIVE SIMULATION</span>
                    </div>
                    <div className="text-[10px] font-mono text-slate-400 bg-black/60 px-2 py-0.5 rounded">
                        SPIN PARAMETER: a* = {spin.toFixed(2)}
                    </div>
                </div>

                <div className="absolute bottom-4 right-4 flex gap-2 z-10">
                    <button onClick={handleSnapshot} className="p-2 bg-slate-800/90 hover:bg-purple-600 text-white rounded-full backdrop-blur border border-slate-600 transition-all" title="Take Snapshot for Comparison">
                        <Camera size={20} />
                    </button>
                    <button onClick={() => setIsPaused(!isPaused)} className="p-2 bg-slate-800/90 hover:bg-cyan-600 text-white rounded-full backdrop-blur border border-slate-600 transition-all">
                        {isPaused ? <Play size={20} /> : <Pause size={20} />}
                    </button>
                </div>
           </div>

           {/* Stats Bar */}
           <div className="grid grid-cols-2 md:grid-cols-4 gap-2">
               <div className="bg-slate-900/80 p-3 rounded-lg border border-slate-800 flex flex-col">
                   <span className="text-[10px] text-slate-500 uppercase">Schwarzschild Radius</span>
                   <span className="text-cyan-400 font-mono font-bold">{formatSci(stats.rs/1000)} km</span>
               </div>
               <div className="bg-slate-900/80 p-3 rounded-lg border border-slate-800 flex flex-col">
                   <span className="text-[10px] text-slate-500 uppercase">Event Horizon (Kerr)</span>
                   <span className="text-purple-400 font-mono font-bold">{formatSci(stats.kerrHorizon/1000)} km</span>
               </div>
               <div className="bg-slate-900/80 p-3 rounded-lg border border-slate-800 flex flex-col">
                   <span className="text-[10px] text-slate-500 uppercase">Hawking Temp</span>
                   <span className="text-orange-400 font-mono font-bold">{formatSci(stats.temp)} K</span>
               </div>
               <div className="bg-slate-900/80 p-3 rounded-lg border border-slate-800 flex flex-col">
                   <span className="text-[10px] text-slate-500 uppercase">ISCO Radius</span>
                   <span className="text-emerald-400 font-mono font-bold">{formatSci(stats.iscoRadius/1000)} km</span>
               </div>
           </div>
        </div>

        {/* RIGHT: Controls & Data */}
        <div className="lg:col-span-4 flex flex-col h-[600px] lg:h-auto">
            
            <div className="flex gap-1 p-1 bg-slate-900 rounded-xl border border-slate-800 mb-4 shrink-0">
                <TabButton active={activeTab} id="controls" label="Controls" icon={Settings} onClick={setActiveTab} />
                <TabButton active={activeTab} id="analysis" label="Analysis" icon={GitCompare} onClick={setActiveTab} />
                <TabButton active={activeTab} id="theory" label="Theory" icon={BookOpen} onClick={setActiveTab} />
            </div>

            <div className="flex-1 overflow-y-auto custom-scrollbar pr-2 space-y-4">
                
                {activeTab === 'controls' && (
                    <div className="space-y-6 animate-in fade-in slide-in-from-bottom-4 duration-300">
                        <div className="bg-slate-900/50 border border-slate-700 p-5 rounded-xl">
                            <div className="flex justify-between mb-4 items-end">
                                <label className="text-sm font-bold text-slate-200 flex items-center gap-2">
                                    <Weight size={16} className="text-cyan-500"/> Mass
                                </label>
                                <span className="text-2xl font-mono text-cyan-400">{formatSci(massInput)} <span className="text-sm text-slate-500">M☉</span></span>
                            </div>
                            <input type="range" min="1" max="1000000" step="1" value={massInput} onChange={(e) => setMassInput(parseFloat(e.target.value))}
                                className="w-full h-2 bg-slate-800 rounded-lg appearance-none cursor-pointer accent-cyan-500 hover:accent-cyan-400" />
                            <div className="flex justify-between mt-2 text-[10px] text-slate-500 font-mono uppercase">
                                <span>Stellar</span>
                                <span>Intermediate</span>
                                <span>Supermassive</span>
                            </div>
                        </div>

                        <div className="bg-slate-900/50 border border-slate-700 p-5 rounded-xl space-y-6">
                            <h3 className="text-xs font-bold text-slate-500 uppercase tracking-wider border-b border-slate-800 pb-2 mb-4">Kerr Metrics & Visuals</h3>
                            <div className="space-y-2">
                                <div className="flex justify-between text-sm">
                                    <span className="text-slate-300 flex items-center gap-2"><RotateCcw size={14} /> Spin Parameter (a*)</span>
                                    <span className="text-purple-400 font-mono">{spin.toFixed(2)}</span>
                                </div>
                                <input type="range" min="0" max="0.99" step="0.01" value={spin} onChange={(e) => setSpin(parseFloat(e.target.value))}
                                    className="w-full h-1.5 bg-slate-800 rounded-lg appearance-none cursor-pointer accent-purple-500" />
                            </div>
                            <div className="space-y-2">
                                <div className="flex justify-between text-sm">
                                    <span className="text-slate-300 flex items-center gap-2"><Wind size={14} /> Accretion Density</span>
                                    <span className="text-orange-400 font-mono">{density.toFixed(1)}</span>
                                </div>
                                <input type="range" min="0" max="2" step="0.1" value={density} onChange={(e) => setDensity(parseFloat(e.target.value))}
                                    className="w-full h-1.5 bg-slate-800 rounded-lg appearance-none cursor-pointer accent-orange-500" />
                            </div>
                            <div className="space-y-2">
                                <div className="flex justify-between text-sm">
                                    <span className="text-slate-300 flex items-center gap-2"><Layers size={14} /> Lensing Strength</span>
                                    <span className="text-emerald-400 font-mono">{lensing.toFixed(1)}x</span>
                                </div>
                                <input type="range" min="0.1" max="3" step="0.1" value={lensing} onChange={(e) => setLensing(parseFloat(e.target.value))}
                                    className="w-full h-1.5 bg-slate-800 rounded-lg appearance-none cursor-pointer accent-emerald-500" />
                            </div>
                            <div className="flex items-center justify-between pt-2">
                                <span className="text-sm text-slate-300 flex items-center gap-2"><Zap size={14}/> Relativistic Jets</span>
                                <button onClick={() => setJets(!jets)} className={`w-12 h-6 rounded-full transition-colors relative ${jets ? 'bg-cyan-600' : 'bg-slate-700'}`}>
                                    <span className={`absolute top-1 w-4 h-4 bg-white rounded-full transition-transform ${jets ? 'left-7' : 'left-1'}`}></span>
                                </button>
                            </div>
                        </div>
                    </div>
                )}

                {activeTab === 'analysis' && (
                    <div className="space-y-4 animate-in fade-in slide-in-from-bottom-4 duration-300">
                        
                        {/* View Toggle */}
                        <div className="grid grid-cols-3 gap-2 bg-slate-900 p-1 rounded-lg border border-slate-800">
                            <button 
                                onClick={() => setAnalysisView('single')} 
                                className={`py-2 text-[10px] font-bold uppercase tracking-wider rounded flex flex-col items-center justify-center gap-1 transition-all ${analysisView === 'single' ? 'bg-slate-800 text-cyan-400 shadow border border-slate-700' : 'text-slate-500 hover:text-slate-300'}`}
                            >
                                <MoveHorizontal size={14}/> Single Metric
                            </button>
                            <button 
                                onClick={() => setAnalysisView('dual')} 
                                className={`py-2 text-[10px] font-bold uppercase tracking-wider rounded flex flex-col items-center justify-center gap-1 transition-all ${analysisView === 'dual' ? 'bg-slate-800 text-orange-400 shadow border border-slate-700' : 'text-slate-500 hover:text-slate-300'}`}
                            >
                                <ArrowRightLeft size={14}/> Dual Correlation
                            </button>
                            <button 
                                onClick={() => setAnalysisView('multi')} 
                                className={`py-2 text-[10px] font-bold uppercase tracking-wider rounded flex flex-col items-center justify-center gap-1 transition-all ${analysisView === 'multi' ? 'bg-slate-800 text-purple-400 shadow border border-slate-700' : 'text-slate-500 hover:text-slate-300'}`}
                            >
                                <Hexagon size={14}/> Multi-Param
                            </button>
                        </div>

                        {/* SINGLE METRIC VIEW */}
                        {analysisView === 'single' && (
                            <>
                                <div className="flex flex-wrap gap-2 p-2 bg-slate-900 rounded-lg border border-slate-800">
                                     {Object.entries(graphOptions).filter(([k]) => k !== 'mass').map(([key, opt]) => (
                                        <button key={key} onClick={() => setGraphMetric(key)}
                                            className={`px-2 py-1 text-xs rounded transition-colors ${graphMetric === key ? 'bg-slate-700 text-white shadow' : 'text-slate-500 hover:text-slate-300'}`}>
                                            {opt.label}
                                        </button>
                                     ))}
                                </div>
                                <div className="bg-slate-900 border border-slate-800 rounded-xl p-4">
                                    <h3 className="text-xs font-bold text-slate-400 mb-4 uppercase flex items-center gap-2">
                                        <MoveHorizontal size={14} /> Comparison
                                    </h3>
                                    <div className="h-48 w-full">
                                        <ResponsiveContainer width="100%" height="100%">
                                            <BarChart data={barData} layout="vertical" margin={{ left: 40 }}>
                                                <CartesianGrid strokeDasharray="3 3" stroke="#1e293b" horizontal={true} vertical={true} />
                                                <XAxis type="number" stroke="#475569" fontSize={10} />
                                                <YAxis type="category" dataKey="name" stroke="#94a3b8" fontSize={10} width={60} />
                                                <Tooltip cursor={{fill: 'transparent'}} contentStyle={{ backgroundColor: '#0f172a', borderColor: '#334155', fontSize: '12px' }} />
                                                <Bar dataKey="val" radius={[0, 4, 4, 0]} barSize={20}>
                                                    {barData.map((entry, index) => (
                                                        <cell key={`cell-${index}`} fill={entry.fill} />
                                                    ))}
                                                </Bar>
                                            </BarChart>
                                        </ResponsiveContainer>
                                    </div>
                                </div>
                                <div className="bg-slate-900 border border-slate-800 rounded-xl p-4">
                                    <h3 className="text-xs font-bold text-slate-400 mb-4 uppercase flex items-center gap-2">
                                        <TrendingUp size={14} /> Trend vs Mass
                                    </h3>
                                    <div className="h-48 w-full">
                                        <ResponsiveContainer width="100%" height="100%">
                                            <ComposedChart margin={{ left: 0 }}>
                                                <CartesianGrid strokeDasharray="3 3" stroke="#1e293b" />
                                                <XAxis dataKey="mass" scale="log" domain={['auto', 'auto']} type="number" stroke="#475569" fontSize={10} tickFormatter={(v) => formatSci(v)} allowDataOverflow />
                                                <YAxis scale="log" domain={['auto', 'auto']} stroke="#475569" fontSize={10} tickFormatter={(v) => formatSci(v)} allowDataOverflow />
                                                <Tooltip contentStyle={{ backgroundColor: '#0f172a', borderColor: '#334155', fontSize: '12px' }} />
                                                <Line data={trendDataSingle} type="monotone" dataKey="val" stroke={selectedOption.color} strokeWidth={2} dot={false} name="Theory Curve" />
                                                <Scatter data={[{ x: massInput, y: getValue(stats, selectedOption.key), name: 'Current', fill: selectedOption.color }, ...snapshots.map((s, i) => ({ x: s.mass, y: getValue(s.stats, selectedOption.key), name: s.name, fill: SNAPSHOT_COLORS[i % SNAPSHOT_COLORS.length] }))]} name="Snapshots" />
                                            </ComposedChart>
                                        </ResponsiveContainer>
                                    </div>
                                </div>
                            </>
                        )}

                        {/* DUAL METRIC VIEW */}
                        {analysisView === 'dual' && (
                            <div className="space-y-4">
                                <div className="grid grid-cols-2 gap-4">
                                    <div className="bg-slate-900 p-2 rounded border border-slate-800">
                                        <label className="block text-[10px] uppercase text-slate-500 mb-1">X-Axis</label>
                                        <select value={dualX} onChange={e => setDualX(e.target.value)} className="w-full bg-slate-800 text-xs text-white p-1 rounded border border-slate-700">
                                            {Object.entries(graphOptions).map(([k, v]) => <option key={k} value={k}>{v.label}</option>)}
                                        </select>
                                    </div>
                                    <div className="bg-slate-900 p-2 rounded border border-slate-800">
                                        <label className="block text-[10px] uppercase text-slate-500 mb-1">Y-Axis</label>
                                        <select value={dualY} onChange={e => setDualY(e.target.value)} className="w-full bg-slate-800 text-xs text-white p-1 rounded border border-slate-700">
                                            {Object.entries(graphOptions).map(([k, v]) => <option key={k} value={k}>{v.label}</option>)}
                                        </select>
                                    </div>
                                </div>

                                <div className="bg-slate-900 border border-slate-800 rounded-xl p-4">
                                    <h3 className="text-xs font-bold text-slate-400 mb-4 uppercase flex items-center gap-2">
                                        <ArrowRightLeft size={14} /> Correlation: {graphOptions[dualX].label} vs {graphOptions[dualY].label}
                                    </h3>
                                    <div className="h-64 w-full">
                                        <ResponsiveContainer width="100%" height="100%">
                                            <ComposedChart margin={{ left: 10, bottom: 20 }}>
                                                <CartesianGrid strokeDasharray="3 3" stroke="#1e293b" />
                                                <XAxis 
                                                    dataKey="x" 
                                                    scale={graphOptions[dualX].log ? "log" : "auto"} 
                                                    domain={['auto', 'auto']} 
                                                    type="number" 
                                                    stroke="#475569" 
                                                    fontSize={10} 
                                                    tickFormatter={(v) => formatSci(v)}
                                                    label={{ value: graphOptions[dualX].unit, position: 'bottom', offset: 0, fill: '#475569', fontSize: 10 }}
                                                    allowDataOverflow
                                                />
                                                <YAxis 
                                                    scale={graphOptions[dualY].log ? "log" : "auto"} 
                                                    domain={['auto', 'auto']} 
                                                    stroke="#475569" 
                                                    fontSize={10} 
                                                    tickFormatter={(v) => formatSci(v)} 
                                                    allowDataOverflow
                                                />
                                                <Tooltip 
                                                    contentStyle={{ backgroundColor: '#0f172a', borderColor: '#334155', fontSize: '12px' }}
                                                    labelFormatter={(v) => `${graphOptions[dualX].label}: ${formatSci(v)}`}
                                                />
                                                
                                                {/* Theory Curve for CURRENT state */}
                                                <Line 
                                                    data={dualCurrentCurve} 
                                                    dataKey="y" 
                                                    stroke="#f97316" 
                                                    strokeWidth={3} 
                                                    dot={false} 
                                                    name="Current Theory"
                                                    type="monotone"
                                                />

                                                {/* Theory Curves for SNAPSHOTS */}
                                                {dualSnapshotCurves.map((s) => (
                                                    <Line 
                                                        key={s.id}
                                                        data={s.data} 
                                                        dataKey="y" 
                                                        stroke={s.color} 
                                                        strokeWidth={1.5} 
                                                        dot={false} 
                                                        name={`${s.name} Theory`}
                                                        strokeDasharray="5 5"
                                                        type="monotone"
                                                    />
                                                ))}
                                                
                                                {/* Scatter Points */}
                                                <Scatter 
                                                    data={dualScatterData} 
                                                    fill="#fff"
                                                    name="State Points" 
                                                />
                                            </ComposedChart>
                                        </ResponsiveContainer>
                                    </div>
                                    <div className="mt-2 p-2 bg-slate-950 rounded text-[10px] text-slate-500 leading-tight border border-slate-800">
                                        <Info className="inline w-3 h-3 mr-1 text-orange-500"/>
                                        <strong>Physics Comparison:</strong> The <span className="text-orange-500 font-bold">Solid Orange Line</span> is the theoretical curve for your current spin. The <span className="text-slate-400 font-bold">Dashed Lines</span> represent the theoretical physics of your saved snapshots. If dashed lines differ from the solid line, it means those black holes operate under different physical rules (due to Spin).
                                    </div>
                                </div>
                            </div>
                        )}

                        {/* MULTI PARAMETER VIEW */}
                        {analysisView === 'multi' && (
                             <div className="bg-slate-900 border border-slate-800 rounded-xl p-4">
                                <h3 className="text-xs font-bold text-slate-400 mb-2 uppercase flex items-center gap-2">
                                    <Hexagon size={14} /> Multi-Dimensional Shape
                                </h3>
                                <div className="h-64 w-full">
                                    <ResponsiveContainer width="100%" height="100%">
                                        <RadarChart cx="50%" cy="50%" outerRadius="80%" data={radarData}>
                                            <PolarGrid stroke="#334155" />
                                            <PolarAngleAxis dataKey="subject" tick={{ fill: '#94a3b8', fontSize: 10 }} />
                                            <PolarRadiusAxis angle={30} domain={[0, 100]} tick={false} axisLine={false} />
                                            
                                            <Radar name="Current" dataKey="Current" stroke="#f97316" fill="#f97316" fillOpacity={0.4} />
                                            {snapshots.length > 0 && <Radar name={snapshots[0].name} dataKey="Snap0" stroke={SNAPSHOT_COLORS[0]} fill={SNAPSHOT_COLORS[0]} fillOpacity={0.3} />}
                                            {snapshots.length > 1 && <Radar name={snapshots[1].name} dataKey="Snap1" stroke={SNAPSHOT_COLORS[1]} fill={SNAPSHOT_COLORS[1]} fillOpacity={0.3} />}
                                            {snapshots.length > 2 && <Radar name={snapshots[2].name} dataKey="Snap2" stroke={SNAPSHOT_COLORS[2]} fill={SNAPSHOT_COLORS[2]} fillOpacity={0.3} />}
                                            
                                            <Legend wrapperStyle={{ fontSize: '10px', marginTop: '10px' }} />
                                            <Tooltip 
                                                contentStyle={{ backgroundColor: '#0f172a', borderColor: '#334155', fontSize: '12px' }} 
                                                formatter={(value) => `${value.toFixed(1)}%`}
                                                labelFormatter={() => ''}
                                            />
                                        </RadarChart>
                                    </ResponsiveContainer>
                                </div>
                                <div className="mt-2 p-2 bg-slate-950 rounded text-[10px] text-slate-500 leading-tight border border-slate-800">
                                    <Info className="inline w-3 h-3 mr-1 text-purple-500"/>
                                    <strong>Normalization:</strong> Axis values are logarithmic (0-100 scale) relative to the min/max of the current set. This allows comparing Spin (linear) with Mass (exponential) on one chart.
                                </div>
                             </div>
                        )}

                        {/* Snapshot Management */}
                        <div className="bg-slate-900 border border-slate-800 rounded-xl p-4">
                             <h3 className="text-xs font-bold text-slate-400 mb-2 uppercase">Saved Snapshots</h3>
                             {snapshots.length === 0 ? (
                                <div className="text-center py-4 text-slate-500 text-xs italic">No snapshots taken yet.</div>
                             ) : (
                                <div className="space-y-2">
                                    {snapshots.map((s, i) => (
                                        <div key={s.id} className="flex items-center justify-between bg-slate-800/50 p-2 rounded border border-slate-700">
                                            <span className="text-xs font-mono text-cyan-400 flex items-center gap-2">
                                                <span className="w-2 h-2 rounded-full" style={{ backgroundColor: SNAPSHOT_COLORS[i % SNAPSHOT_COLORS.length] }}></span>
                                                {s.name}
                                            </span>
                                            <button onClick={() => removeSnapshot(s.id)} className="text-slate-500 hover:text-red-400"><RotateCcw size={14}/></button>
                                        </div>
                                    ))}
                                </div>
                             )}
                             {snapshots.length > 0 && (
                                 <button onClick={() => setSnapshots([])} className="w-full py-1 mt-2 text-[10px] text-red-400 bg-red-950/20 hover:bg-red-950/40 border border-red-900/50 rounded uppercase tracking-wider">Clear All</button>
                             )}
                        </div>
                    </div>
                )}

                {activeTab === 'theory' && (
                    <div className="space-y-6 animate-in fade-in slide-in-from-bottom-4 duration-300">
                        
                        <EquationBlock 
                            title="Schwarzschild Radius" 
                            formulaNode={<div className="flex items-center justify-center"><MathSymbol>R</MathSymbol><sub className="text-xs">s</sub><span className="mx-2">=</span><MathFraction top={<>2<MathSymbol>G</MathSymbol><MathSymbol>M</MathSymbol></>} bottom={<><MathSymbol>c</MathSymbol><sup>2</sup></>} /></div>}
                            description="The boundary radius (Event Horizon) for a non-rotating black hole. Any mass compressed below this radius will collapse into a singularity."
                            variables={[
                                {sym: 'G', desc: 'Gravitational Constant'},
                                {sym: 'M', desc: 'Mass'},
                                {sym: 'c', desc: 'Speed of Light'}
                            ]}
                        />
                        <EquationBlock 
                            title="Kerr Event Horizon" 
                            formulaNode={
                                <div className="flex items-center justify-center">
                                    <MathSymbol>r</MathSymbol><sub className="text-xs">+</sub><span className="mx-2">=</span>
                                    <MathSymbol>M</MathSymbol><span className="mx-2">+</span>
                                    <span>&radic;</span><span className="border-t border-slate-400 px-1"><MathSymbol>M</MathSymbol><sup>2</sup> - <MathSymbol>a</MathSymbol><sup>2</sup></span>
                                </div>
                            }
                            description="For a rotating black hole, the horizon radius shrinks as spin ('a') increases. 'a' is the angular momentum per unit mass (J/M)."
                            variables={[
                                {sym: 'a', desc: 'Spin Parameter (0 to 1)'},
                                {sym: 'M', desc: 'Geometric Mass (GM/c²)'}
                            ]}
                        />
                        <EquationBlock 
                            title="Hawking Temperature" 
                            formulaNode={
                                <div className="flex items-center justify-center">
                                    <MathSymbol>T</MathSymbol><sub className="text-xs">H</sub><span className="mx-2">=</span>
                                    <MathFraction top={<><MathSymbol>ℏ</MathSymbol><MathSymbol>c</MathSymbol><sup>3</sup></>} bottom={<>8<MathSymbol>π</MathSymbol><MathSymbol>G</MathSymbol><MathSymbol>M</MathSymbol><MathSymbol>k</MathSymbol><sub className="text-xs">B</sub></>} />
                                </div>
                            }
                            description="Black holes are not perfectly black; they emit quantum radiation. Smaller black holes are hotter and evaporate faster."
                            variables={[
                                {sym: 'ℏ', desc: 'Reduced Planck Constant'},
                                {sym: 'kB', desc: 'Boltzmann Constant'},
                                {sym: 'T', desc: 'Temperature (Kelvin)'}
                            ]}
                        />
                        <EquationBlock 
                            title="Innermost Stable Circular Orbit (ISCO)" 
                            formulaNode={
                                <div className="flex flex-col gap-2 text-center">
                                    <div><MathSymbol>R</MathSymbol><sub className="text-xs">isco</sub> <span className="text-sm text-slate-500">(Non-rotating)</span> = 6<MathSymbol>M</MathSymbol></div>
                                    <div><MathSymbol>R</MathSymbol><sub className="text-xs">isco</sub> <span className="text-sm text-slate-500">(Max Spin)</span> = 1<MathSymbol>M</MathSymbol></div>
                                </div>
                            }
                            description="The closest distance matter (accretion disk) can orbit safely without falling in. Spin allows matter to orbit much closer."
                            variables={[
                                {sym: 'M', desc: 'Geometric Mass'}
                            ]}
                        />
                        <EquationBlock 
                            title="Tidal Force (Spaghettification)" 
                            formulaNode={
                                <div className="flex items-center justify-center">
                                    <MathSymbol>F</MathSymbol><sub className="text-xs">tidal</sub><span className="mx-2">≈</span>
                                    <MathFraction top={<>2<MathSymbol>G</MathSymbol><MathSymbol>M</MathSymbol><MathSymbol>d</MathSymbol></>} bottom={<><MathSymbol>R</MathSymbol><sup>3</sup></>} />
                                </div>
                            }
                            description="The difference in gravitational pull across an object of length 'd' at distance 'R'. This force stretches objects vertically."
                            variables={[
                                {sym: 'd', desc: 'Length of Object'},
                                {sym: 'R', desc: 'Distance from Center'}
                            ]}
                        />
                        <EquationBlock 
                            title="Relativistic Doppler Beaming" 
                            formulaNode={
                                <div className="flex items-center justify-center">
                                    <MathSymbol>D</MathSymbol><span className="mx-2">=</span>
                                    <MathFraction top="1" bottom={<><MathSymbol>γ</MathSymbol>(1 - <MathSymbol>β</MathSymbol>cos<MathSymbol>θ</MathSymbol>)</>} />
                                </div>
                            }
                            description="Why one side of the black hole looks brighter. Light moving towards the observer is boosted in intensity and frequency (Blue-shift)."
                            variables={[
                                {sym: 'γ', desc: 'Lorentz Factor'},
                                {sym: 'β', desc: 'Velocity / c'},
                                {sym: 'θ', desc: 'Angle to Observer'}
                            ]}
                        />
                         <EquationBlock 
                            title="Evaporation Lifetime" 
                            formulaNode={
                                <div className="flex items-center justify-center">
                                    <MathSymbol>t</MathSymbol><sub className="text-xs">evap</sub><span className="mx-2">≈</span>
                                    <MathFraction top={<>5120<MathSymbol>π</MathSymbol><MathSymbol>G</MathSymbol><sup>2</sup><MathSymbol>M</MathSymbol><sup>3</sup></>} bottom={<><MathSymbol>ℏ</MathSymbol><MathSymbol>c</MathSymbol><sup>4</sup></>} />
                                </div>
                            }
                            description="The time it takes for a black hole to lose all its mass via Hawking Radiation. It is proportional to the cube of the mass."
                            variables={[
                                {sym: 't', desc: 'Time (Seconds)'},
                                {sym: 'M', desc: 'Initial Mass'}
                            ]}
                        />

                    </div>
                )}

            </div>
        </div>

      </main>
    </div>
  );
}
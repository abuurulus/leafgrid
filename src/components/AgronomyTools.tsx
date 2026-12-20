import React, { useCallback, useEffect, useMemo, useState } from 'react';
import {
  Calculator,
  Calendar,
  CheckCircle2,
  CloudRain,
  Compass,
  Droplets,
  FlaskConical,
  Loader2,
  MapPin,
  Thermometer,
  Wind,
} from 'lucide-react';
import { CROPS } from '../data/taxonomy';
import { calculateFertilizerPlan } from '../data/treatments';
import {
  calculateSprayMix,
  LandUnit,
  SprayPresetPrefill,
  SprayUnit,
} from '../data/sprayCalculator';
import { DeployGuide } from './DeployGuide';

interface AgronomyToolsProps {
  sprayPrefill?: SprayPresetPrefill | null;
}

interface WeatherRiskPayload {
  latitude: number;
  longitude: number;
  timezone: string;
  current: {
    temperatureC: number;
    relativeHumidityPct: number;
    precipitationMm: number;
    windSpeedKmh: number;
  };
  risk: {
    fungalRisk: 'Low' | 'Moderate' | 'High';
    bacterialRisk: 'Low' | 'Moderate' | 'High';
    pestRisk: 'Low' | 'Moderate' | 'High';
    sprayWindow: string;
    advisory: string;
  };
  daily: Array<{
    date: string;
    tempMaxC: number;
    tempMinC: number;
    precipProbPct: number;
    maxWindKmh: number;
  }>;
}

const REGION_PRESETS = [
  { id: 'bogura', label: 'Bogura, Bangladesh', lat: 24.8481, lon: 89.373 },
  { id: 'dhaka', label: 'Dhaka, Bangladesh', lat: 23.8103, lon: 90.4125 },
  { id: 'lucknow', label: 'Lucknow, India', lat: 26.8467, lon: 80.9462 },
  { id: 'nairobi', label: 'Nairobi, Kenya', lat: -1.2921, lon: 36.8219 },
  { id: 'fresno', label: 'Fresno, USA', lat: 36.7378, lon: -119.7871 },
] as const;

export const AgronomyTools: React.FC<AgronomyToolsProps> = ({ sprayPrefill = null }) => {
  // 1. Plot NPK Fertilizer Calculator state
  const [fertCropId, setFertCropId] = useState<string>('rice');
  const [areaValue, setAreaValue] = useState<string>('1');
  const [areaUnit, setAreaUnit] = useState<'ha' | 'acre' | 'bigha'>('acre');
  const [soilN, setSoilN] = useState<'low' | 'med' | 'high'>('med');
  const [soilP, setSoilP] = useState<'low' | 'med' | 'high'>('med');
  const [soilK, setSoilK] = useState<'low' | 'med' | 'high'>('med');

  // 1b. Tank-Mix Spray Dosage & PHI Harvest Safety Calculator state
  const [sprayProduct, setSprayProduct] = useState<string>('Mancozeb 75% WP');
  const [sprayDose, setSprayDose] = useState<string>('2.5');
  const [sprayDoseUnit, setSprayDoseUnit] = useState<SprayUnit>('g');
  const [tankSizeL, setTankSizeL] = useState<string>('16');
  const [sprayVolPerHa, setSprayVolPerHa] = useState<string>('450');
  const [sprayArea, setSprayArea] = useState<string>('1');
  const [sprayLandUnit, setSprayLandUnit] = useState<LandUnit>('acre');
  const [sprayPhiDays, setSprayPhiDays] = useState<string>('14');
  const [sprayDateIso, setSprayDateIso] = useState<string>(() => new Date().toISOString().slice(0, 10));

  useEffect(() => {
    if (!sprayPrefill) return;
    setSprayProduct(sprayPrefill.productName);
    setSprayDose(String(sprayPrefill.dosePerLiter));
    setSprayDoseUnit(sprayPrefill.doseUnit);
    setSprayPhiDays(String(sprayPrefill.phiDays));
    requestAnimationFrame(() => {
      document.getElementById('spray-calculator-section')?.scrollIntoView({ behavior: 'smooth', block: 'start' });
    });
  }, [sprayPrefill]);

  const sprayPlan = useMemo(() => {
    return calculateSprayMix({
      productName: sprayProduct,
      dosePerLiter: Number(sprayDose) || 2,
      doseUnit: sprayDoseUnit,
      tankSizeLiters: Number(tankSizeL) || 16,
      sprayVolumeLitersPerHa: Number(sprayVolPerHa) || 450,
      areaValue: Number(sprayArea) || 1,
      landUnit: sprayLandUnit,
      phiDays: Number(sprayPhiDays) || 0,
      applicationDateIso: sprayDateIso,
    });
  }, [sprayArea, sprayDateIso, sprayDose, sprayDoseUnit, sprayLandUnit, sprayPhiDays, sprayProduct, sprayVolPerHa, tankSizeL]);

  const fertPlan = useMemo(() => {
    const numArea = Math.max(0.05, Number(areaValue) || 1);
    return calculateFertilizerPlan({
      cropId: fertCropId,
      areaValue: numArea,
      unit: areaUnit,
      soilN,
      soilP,
      soilK,
    });
  }, [areaUnit, areaValue, fertCropId, soilK, soilN, soilP]);

  // 2. Weather & Spray Risk state
  const [selectedPreset, setSelectedPreset] = useState<string>('bogura');
  const [latInput, setLatInput] = useState<string>('24.8481');
  const [lonInput, setLonInput] = useState<string>('89.3730');
  const [weatherLoading, setWeatherLoading] = useState(false);
  const [weatherError, setWeatherError] = useState<string | null>(null);
  const [weatherData, setWeatherData] = useState<WeatherRiskPayload | null>(null);

  const fetchWeatherRisk = useCallback(async (latNum: number, lonNum: number) => {
    setWeatherLoading(true);
    setWeatherError(null);
    try {
      const res = await fetch(
        `/api/weather-risk?lat=${encodeURIComponent(latNum)}&lon=${encodeURIComponent(lonNum)}`
      );
      const data = await res.json();
      if (!res.ok) {
        throw new Error(data.error || 'Failed to fetch field weather');
      }
      setWeatherData(data as WeatherRiskPayload);
    } catch (err) {
      setWeatherError(err instanceof Error ? err.message : 'Unable to load weather forecast');
    } finally {
      setWeatherLoading(false);
    }
  }, []);

  useEffect(() => {
    void fetchWeatherRisk(24.8481, 89.373);
  }, [fetchWeatherRisk]);

  const handleUseMyGps = () => {
    if (!navigator.geolocation) {
      setWeatherError('Browser GPS geolocation is unavailable — choose a region preset or enter coordinates.');
      return;
    }
    setWeatherLoading(true);
    setWeatherError(null);
    navigator.geolocation.getCurrentPosition(
      (pos) => {
        const lat = Number(pos.coords.latitude.toFixed(4));
        const lon = Number(pos.coords.longitude.toFixed(4));
        setSelectedPreset('custom');
        setLatInput(String(lat));
        setLonInput(String(lon));
        void fetchWeatherRisk(lat, lon);
      },
      (err) => {
        setWeatherLoading(false);
        setWeatherError(`GPS permission unavailable (${err.message}). Select a region or enter coordinates.`);
      },
      { timeout: 8000 }
    );
  };

  const handleCustomWeatherSubmit = (e: React.FormEvent) => {
    e.preventDefault();
    const lat = Number(latInput);
    const lon = Number(lonInput);
    if (!Number.isFinite(lat) || !Number.isFinite(lon) || lat < -90 || lat > 90 || lon < -180 || lon > 180) {
      setWeatherError('Enter valid numeric latitude (-90 to 90) and longitude (-180 to 180).');
      return;
    }
    setSelectedPreset('custom');
    void fetchWeatherRisk(lat, lon);
  };

  const riskTextTone = (level: 'Low' | 'Moderate' | 'High') =>
    level === 'High'
      ? 'text-rose-700'
      : level === 'Moderate'
        ? 'text-amber-700'
        : 'text-[#006C61]';

  return (
    <div className="space-y-6 pb-8">
      <section className="mx-auto max-w-[1400px] px-4 sm:px-6 pt-5 space-y-6">
        <div className="border border-[#E5E7EB] bg-white rounded-2xl p-5 sm:p-6 space-y-1.5">
          <h1 className="text-xl font-bold text-slate-900 text-balance">
            Field Agronomy Tools &amp; Plot Calculators
          </h1>
          <p className="text-sm text-slate-600 max-w-3xl leading-relaxed">
            Calculate plot-specific NPK fertilizer doses (Urea, DAP, MOP in kg and 50 kg bags) across all 37 crops, check live Open-Meteo disease &amp; spray wind conditions, and install LeafGrid offline on mobile.
          </p>
        </div>

        <div className="grid grid-cols-1 lg:grid-cols-12 gap-6 items-start">
          {/* Left 6 Cols: NPK Fertilizer Calculator */}
          <section
            className="lg:col-span-6 border border-[#E5E7EB] bg-white rounded-2xl p-5 sm:p-6 space-y-5"
            aria-labelledby="npk-calculator-heading"
            data-testid="fertilizer-calculator"
          >
            <div className="flex items-start justify-between gap-3">
              <div className="space-y-1">
                <div className="inline-flex items-center gap-2 text-xs font-semibold text-[#006C61]">
                  <Calculator className="h-4 w-4" aria-hidden="true" />
                  <span>NPK Plot Calculator</span>
                </div>
                <h2 id="npk-calculator-heading" className="text-base font-bold text-slate-900">
                  Fertilizer Dose &amp; Split Schedule
                </h2>
              </div>
              <span className="font-mono text-xs text-slate-500 tabular-nums">
                {fertPlan.areaHa} ha equivalent
              </span>
            </div>

            <div className="grid grid-cols-1 sm:grid-cols-3 gap-3">
              <div className="sm:col-span-1">
                <label htmlFor="fert-crop" className="block text-xs font-medium text-slate-600 mb-1">
                  Crop Species
                </label>
                <select
                  id="fert-crop"
                  value={fertCropId}
                  onChange={(e) => setFertCropId(e.target.value)}
                  className="w-full h-11 rounded-lg border border-slate-300 bg-white px-3 text-sm text-slate-900"
                >
                  {CROPS.map((c) => (
                    <option key={c.id} value={c.id}>
                      {c.label}
                    </option>
                  ))}
                </select>
              </div>

              <div>
                <label htmlFor="fert-area" className="block text-xs font-medium text-slate-600 mb-1">
                  Plot Area
                </label>
                <input
                  id="fert-area"
                  type="number"
                  step="0.1"
                  min="0.05"
                  max="5000"
                  value={areaValue}
                  onChange={(e) => setAreaValue(e.target.value)}
                  className="w-full h-11 rounded-lg border border-slate-300 bg-white px-3 font-mono text-sm text-slate-900 tabular-nums"
                />
              </div>

              <div>
                <label htmlFor="fert-unit" className="block text-xs font-medium text-slate-600 mb-1">
                  Land Unit
                </label>
                <select
                  id="fert-unit"
                  value={areaUnit}
                  onChange={(e) => setAreaUnit(e.target.value as 'ha' | 'acre' | 'bigha')}
                  className="w-full h-11 rounded-lg border border-slate-300 bg-white px-3 text-sm text-slate-900"
                >
                  <option value="acre">Acre</option>
                  <option value="ha">Hectare</option>
                  <option value="bigha">Bigha (33 Decimal)</option>
                </select>
              </div>
            </div>

            {/* Soil N-P-K Fertility Status */}
            <div className="grid grid-cols-3 gap-3">
              {(
                [
                  { id: 'soil-n', label: 'Soil Nitrogen (N)', val: soilN, set: setSoilN },
                  { id: 'soil-p', label: 'Soil Phosphorus (P)', val: soilP, set: setSoilP },
                  { id: 'soil-k', label: 'Soil Potassium (K)', val: soilK, set: setSoilK },
                ] as const
              ).map((item) => (
                <div key={item.id}>
                  <label htmlFor={item.id} className="block text-[11px] font-medium text-slate-600 mb-1 truncate">
                    {item.label}
                  </label>
                  <select
                    id={item.id}
                    value={item.val}
                    onChange={(e) => item.set(e.target.value as 'low' | 'med' | 'high')}
                    className="w-full h-10 rounded-lg border border-slate-300 bg-white px-2.5 text-xs font-medium text-slate-900"
                  >
                    <option value="low">Low (+15%)</option>
                    <option value="med">Medium (Std)</option>
                    <option value="high">High (-22%)</option>
                  </select>
                </div>
              ))}
            </div>

            {/* Calculated Bag Outputs */}
            <div className="border-t border-slate-100 pt-4 space-y-3">
              <div className="grid grid-cols-3 gap-4 text-center sm:text-left">
                <div>
                  <div className="text-xs text-slate-500">Urea (46-0-0)</div>
                  <div className="font-mono text-xl font-bold text-slate-900 tabular-nums" data-testid="fert-urea-kg">
                    {fertPlan.ureaKg} kg
                  </div>
                  <div className="font-mono text-xs text-[#006C61] tabular-nums">
                    {fertPlan.ureaBags50kg} bags (50 kg)
                  </div>
                </div>
                <div>
                  <div className="text-xs text-slate-500">DAP (18-46-0)</div>
                  <div className="font-mono text-xl font-bold text-slate-900 tabular-nums" data-testid="fert-dap-kg">
                    {fertPlan.dapKg} kg
                  </div>
                  <div className="font-mono text-xs text-[#006C61] tabular-nums">
                    {fertPlan.dapBags50kg} bags (50 kg)
                  </div>
                </div>
                <div>
                  <div className="text-xs text-slate-500">MOP (0-0-60)</div>
                  <div className="font-mono text-xl font-bold text-slate-900 tabular-nums" data-testid="fert-mop-kg">
                    {fertPlan.mopKg} kg
                  </div>
                  <div className="font-mono text-xs text-[#006C61] tabular-nums">
                    {fertPlan.mopBags50kg} bags (50 kg)
                  </div>
                </div>
              </div>

              <div className="pt-3 border-t border-slate-100 text-xs text-slate-600 space-y-2">
                <div className="flex flex-wrap items-center justify-between gap-2">
                  <span className="font-semibold text-slate-900">
                    Application Split Timing ({fertPlan.cropLabel})
                  </span>
                  <span className="font-mono text-[11px] text-slate-500 tabular-nums">
                    Pure N-P-K: {fertPlan.nRequiredKg} · {fertPlan.pRequiredKg} · {fertPlan.kRequiredKg} kg
                  </span>
                </div>
                <ol className="space-y-1.5 list-decimal list-inside text-slate-700 leading-relaxed">
                  {fertPlan.splits.map((s, idx) => (
                    <li key={idx}>{s}</li>
                  ))}
                </ol>
              </div>
            </div>
          </section>

          {/* Right 6 Cols: Live Weather & Spray Risk Advisory */}
          <section
            className="lg:col-span-6 border border-[#E5E7EB] bg-white rounded-2xl p-5 sm:p-6 space-y-5"
            aria-labelledby="weather-risk-heading"
            data-testid="weather-risk-panel"
          >
            <div className="flex flex-wrap items-start justify-between gap-3">
              <div className="space-y-1">
                <div className="inline-flex items-center gap-2 text-xs font-semibold text-[#006C61]">
                  <CloudRain className="h-4 w-4" aria-hidden="true" />
                  <span>Live Agronomy Weather</span>
                </div>
                <h2 id="weather-risk-heading" className="text-base font-bold text-slate-900">
                  Spray Window &amp; Outbreak Risk Monitor
                </h2>
              </div>

              <button
                type="button"
                onClick={handleUseMyGps}
                disabled={weatherLoading}
                className="inline-flex items-center gap-1.5 rounded-lg border border-slate-300 bg-white px-3 py-2 text-xs font-semibold text-slate-800 hover:bg-slate-50 disabled:opacity-50 min-h-[40px]"
              >
                <Compass className="h-3.5 w-3.5 text-[#0158DA]" aria-hidden="true" />
                <span>Use GPS Location</span>
              </button>
            </div>

            {/* Region Presets */}
            <div className="flex flex-wrap gap-1.5">
              {REGION_PRESETS.map((preset) => (
                <button
                  key={preset.id}
                  type="button"
                  onClick={() => {
                    setSelectedPreset(preset.id);
                    setLatInput(String(preset.lat));
                    setLonInput(String(preset.lon));
                    void fetchWeatherRisk(preset.lat, preset.lon);
                  }}
                  className={`rounded-lg border px-2.5 py-1.5 text-xs font-medium transition-colors min-h-[36px] ${
                    selectedPreset === preset.id
                      ? 'border-[#0158DA] bg-[#E6EEFB] text-[#0158DA] font-semibold'
                      : 'border-slate-200 bg-slate-50 text-slate-700 hover:bg-slate-100'
                  }`}
                >
                  {preset.label}
                </button>
              ))}
            </div>

            {/* Custom Coordinates Form */}
            <form onSubmit={handleCustomWeatherSubmit} className="grid grid-cols-1 sm:grid-cols-12 gap-2 items-end">
              <div className="sm:col-span-4">
                <label htmlFor="weather-lat" className="block text-[11px] font-medium text-slate-600 mb-1">
                  Latitude
                </label>
                <input
                  id="weather-lat"
                  type="text"
                  value={latInput}
                  onChange={(e) => setLatInput(e.target.value)}
                  className="w-full h-10 rounded-lg border border-slate-300 bg-white px-2.5 font-mono text-xs text-slate-900 tabular-nums"
                />
              </div>
              <div className="sm:col-span-4">
                <label htmlFor="weather-lon" className="block text-[11px] font-medium text-slate-600 mb-1">
                  Longitude
                </label>
                <input
                  id="weather-lon"
                  type="text"
                  value={lonInput}
                  onChange={(e) => setLonInput(e.target.value)}
                  className="w-full h-10 rounded-lg border border-slate-300 bg-white px-2.5 font-mono text-xs text-slate-900 tabular-nums"
                />
              </div>
              <div className="sm:col-span-4">
                <button
                  type="submit"
                  disabled={weatherLoading}
                  className="w-full h-10 rounded-lg bg-[#0158DA] px-3 text-xs font-semibold text-white hover:bg-[#0146B0] disabled:opacity-50"
                >
                  {weatherLoading ? 'Updating…' : 'Check Field Weather'}
                </button>
              </div>
            </form>

            {weatherError && (
              <div role="alert" className="rounded-lg border border-rose-200 bg-rose-50 px-3 py-2 text-xs text-rose-800">
                {weatherError}
              </div>
            )}

            {weatherLoading && !weatherData && (
              <div className="py-8 flex items-center justify-center gap-2 text-xs text-slate-500">
                <Loader2 className="h-4 w-4 animate-spin text-[#0158DA]" aria-hidden="true" />
                <span>Fetching live Open-Meteo field conditions…</span>
              </div>
            )}

            {weatherData && (
              <div className="border-t border-slate-100 pt-4 space-y-4">
                <div className="flex flex-wrap items-center justify-between gap-2 text-xs">
                  <span className="inline-flex items-center gap-1.5 font-semibold text-slate-900">
                    <MapPin className="h-3.5 w-3.5 text-[#0158DA]" aria-hidden="true" />
                    <span className="font-mono tabular-nums">
                      {weatherData.latitude.toFixed(2)}, {weatherData.longitude.toFixed(2)}
                    </span>
                    <span className="text-slate-400">·</span>
                    <span className="text-slate-600">{weatherData.timezone}</span>
                  </span>
                  <span
                    className={`font-semibold ${
                      weatherData.risk.sprayWindow.startsWith('Avoid')
                        ? 'text-rose-700'
                        : weatherData.risk.sprayWindow.startsWith('Caution')
                          ? 'text-amber-700'
                          : 'text-[#006C61]'
                    }`}
                  >
                    {weatherData.risk.sprayWindow}
                  </span>
                </div>

                <div className="grid grid-cols-2 sm:grid-cols-4 gap-4 py-2 border-y border-slate-100 text-xs">
                  <div>
                    <div className="text-slate-500 inline-flex items-center gap-1">
                      <Thermometer className="h-3.5 w-3.5" aria-hidden="true" />
                      <span>Temp</span>
                    </div>
                    <div className="font-mono text-base font-bold text-slate-900 tabular-nums">
                      {weatherData.current.temperatureC.toFixed(1)}°C
                    </div>
                  </div>
                  <div>
                    <div className="text-slate-500 inline-flex items-center gap-1">
                      <Droplets className="h-3.5 w-3.5" aria-hidden="true" />
                      <span>Humidity</span>
                    </div>
                    <div className="font-mono text-base font-bold text-slate-900 tabular-nums">
                      {Math.round(weatherData.current.relativeHumidityPct)}%
                    </div>
                  </div>
                  <div>
                    <div className="text-slate-500 inline-flex items-center gap-1">
                      <Wind className="h-3.5 w-3.5" aria-hidden="true" />
                      <span>Wind</span>
                    </div>
                    <div className="font-mono text-base font-bold text-slate-900 tabular-nums">
                      {weatherData.current.windSpeedKmh.toFixed(1)} km/h
                    </div>
                  </div>
                  <div>
                    <div className="text-slate-500 inline-flex items-center gap-1">
                      <CloudRain className="h-3.5 w-3.5" aria-hidden="true" />
                      <span>Rain Now</span>
                    </div>
                    <div className="font-mono text-base font-bold text-slate-900 tabular-nums">
                      {weatherData.current.precipitationMm.toFixed(1)} mm
                    </div>
                  </div>
                </div>

                <div className="grid grid-cols-3 gap-3 text-xs">
                  <div>
                    <div className="text-slate-500">Fungal Pressure</div>
                    <div className={`font-semibold ${riskTextTone(weatherData.risk.fungalRisk)}`}>
                      {weatherData.risk.fungalRisk}
                    </div>
                  </div>
                  <div>
                    <div className="text-slate-500">Bacterial Pressure</div>
                    <div className={`font-semibold ${riskTextTone(weatherData.risk.bacterialRisk)}`}>
                      {weatherData.risk.bacterialRisk}
                    </div>
                  </div>
                  <div>
                    <div className="text-slate-500">Sap-Pest Pressure</div>
                    <div className={`font-semibold ${riskTextTone(weatherData.risk.pestRisk)}`}>
                      {weatherData.risk.pestRisk}
                    </div>
                  </div>
                </div>

                <p className="text-xs text-slate-600 leading-relaxed">{weatherData.risk.advisory}</p>

                {weatherData.daily.length > 0 && (
                  <div className="overflow-x-auto border-t border-slate-100 pt-2">
                    <table className="w-full text-xs text-left">
                      <thead>
                        <tr className="text-slate-500 border-b border-slate-100">
                          <th className="py-1.5 font-medium">Date</th>
                          <th className="py-1.5 font-medium text-right">Min/Max °C</th>
                          <th className="py-1.5 font-medium text-right">Rain Prob</th>
                          <th className="py-1.5 font-medium text-right">Max Wind</th>
                        </tr>
                      </thead>
                      <tbody className="divide-y divide-slate-100 font-mono tabular-nums text-slate-800">
                        {weatherData.daily.map((d) => (
                          <tr key={d.date}>
                            <td className="py-1.5">{d.date}</td>
                            <td className="py-1.5 text-right">
                              {Math.round(d.tempMinC)}° / {Math.round(d.tempMaxC)}°
                            </td>
                            <td className="py-1.5 text-right">{d.precipProbPct}%</td>
                            <td className="py-1.5 text-right">{d.maxWindKmh.toFixed(0)} km/h</td>
                          </tr>
                        ))}
                      </tbody>
                    </table>
                  </div>
                )}
              </div>
            )}
          </section>
        </div>

        {/* Full-Width Tank-Mix Spray Dosage & PHI Harvest Safety Calculator */}
        <section
          id="spray-calculator-section"
          className="scroll-mt-20 border border-[#E5E7EB] bg-white rounded-2xl p-5 sm:p-6 space-y-5"
          aria-labelledby="spray-calculator-heading"
          data-testid="spray-calculator"
        >
          <div className="flex flex-wrap items-start justify-between gap-3">
            <div className="space-y-1">
              <div className="inline-flex items-center gap-2 text-xs font-semibold text-[#0158DA]">
                <FlaskConical className="h-4 w-4" aria-hidden="true" />
                <span>Spray Tank-Mix Calculator</span>
              </div>
              <h2 id="spray-calculator-heading" className="text-base font-bold text-slate-900">
                Knapsack Tank Dosage &amp; Safe Harvest Date (PHI)
              </h2>
            </div>
            {sprayPrefill?.cropLabel && (
              <span className="rounded-md bg-[#E6EEFB] px-2.5 py-1 text-xs font-semibold text-[#0158DA]">
                Pre-filled from {sprayPrefill.cropLabel} diagnosis
              </span>
            )}
          </div>

          <div className="grid grid-cols-1 lg:grid-cols-12 gap-6 items-start">
            <div className="lg:col-span-7 grid grid-cols-1 sm:grid-cols-3 gap-3">
              <div className="sm:col-span-2">
                <label htmlFor="spray-product" className="block text-xs font-medium text-slate-600 mb-1">
                  Product / Active Ingredient
                </label>
                <input
                  id="spray-product"
                  type="text"
                  value={sprayProduct}
                  onChange={(e) => setSprayProduct(e.target.value)}
                  className="w-full h-11 rounded-lg border border-slate-300 bg-white px-3 text-sm text-slate-900"
                />
              </div>

              <div>
                <label htmlFor="spray-dose" className="block text-xs font-medium text-slate-600 mb-1">
                  Dose per Liter
                </label>
                <div className="flex gap-1.5">
                  <input
                    id="spray-dose"
                    type="number"
                    step="0.1"
                    min="0.05"
                    max="100"
                    value={sprayDose}
                    onChange={(e) => setSprayDose(e.target.value)}
                    className="w-full h-11 rounded-lg border border-slate-300 bg-white px-2.5 font-mono text-sm text-slate-900 tabular-nums"
                  />
                  <select
                    aria-label="Dose unit"
                    value={sprayDoseUnit}
                    onChange={(e) => setSprayDoseUnit(e.target.value as SprayUnit)}
                    className="h-11 rounded-lg border border-slate-300 bg-white px-2 text-xs font-semibold text-slate-900"
                  >
                    <option value="g">g/L</option>
                    <option value="mL">mL/L</option>
                  </select>
                </div>
              </div>

              <div>
                <label htmlFor="spray-area" className="block text-xs font-medium text-slate-600 mb-1">
                  Field Area
                </label>
                <input
                  id="spray-area"
                  type="number"
                  step="0.1"
                  min="0.05"
                  max="5000"
                  value={sprayArea}
                  onChange={(e) => setSprayArea(e.target.value)}
                  className="w-full h-11 rounded-lg border border-slate-300 bg-white px-3 font-mono text-sm text-slate-900 tabular-nums"
                />
              </div>

              <div>
                <label htmlFor="spray-land-unit" className="block text-xs font-medium text-slate-600 mb-1">
                  Land Unit
                </label>
                <select
                  id="spray-land-unit"
                  value={sprayLandUnit}
                  onChange={(e) => setSprayLandUnit(e.target.value as LandUnit)}
                  className="w-full h-11 rounded-lg border border-slate-300 bg-white px-3 text-sm text-slate-900"
                >
                  <option value="acre">Acre</option>
                  <option value="ha">Hectare</option>
                  <option value="bigha">Bigha (33 Decimal)</option>
                </select>
              </div>

              <div>
                <label htmlFor="spray-tank" className="block text-xs font-medium text-slate-600 mb-1">
                  Sprayer Tank (Liters)
                </label>
                <input
                  id="spray-tank"
                  type="number"
                  step="1"
                  min="1"
                  max="2000"
                  value={tankSizeL}
                  onChange={(e) => setTankSizeL(e.target.value)}
                  className="w-full h-11 rounded-lg border border-slate-300 bg-white px-3 font-mono text-sm text-slate-900 tabular-nums"
                />
              </div>

              <div>
                <label htmlFor="spray-vol" className="block text-xs font-medium text-slate-600 mb-1">
                  Water Volume (L/ha)
                </label>
                <input
                  id="spray-vol"
                  type="number"
                  step="25"
                  min="50"
                  max="2000"
                  value={sprayVolPerHa}
                  onChange={(e) => setSprayVolPerHa(e.target.value)}
                  className="w-full h-11 rounded-lg border border-slate-300 bg-white px-3 font-mono text-sm text-slate-900 tabular-nums"
                />
              </div>

              <div>
                <label htmlFor="spray-date" className="block text-xs font-medium text-slate-600 mb-1">
                  Spray Date
                </label>
                <input
                  id="spray-date"
                  type="date"
                  value={sprayDateIso}
                  onChange={(e) => setSprayDateIso(e.target.value)}
                  className="w-full h-11 rounded-lg border border-slate-300 bg-white px-2.5 text-xs text-slate-900"
                />
              </div>

              <div>
                <label htmlFor="spray-phi" className="block text-xs font-medium text-slate-600 mb-1">
                  Pre-Harvest Interval (PHI)
                </label>
                <input
                  id="spray-phi"
                  type="number"
                  min="0"
                  max="120"
                  value={sprayPhiDays}
                  onChange={(e) => setSprayPhiDays(e.target.value)}
                  className="w-full h-11 rounded-lg border border-slate-300 bg-white px-3 font-mono text-sm text-slate-900 tabular-nums"
                />
              </div>
            </div>

            <div className="lg:col-span-5 rounded-2xl bg-[#E6EEFB] p-5 space-y-4">
              <div className="grid grid-cols-2 gap-4">
                <div>
                  <div className="text-[11px] font-medium text-[#3C4043]">Total Product Needed</div>
                  <div
                    className="font-mono text-2xl font-bold text-[#0158DA] tabular-nums mt-0.5"
                    data-testid="spray-total-product"
                  >
                    {sprayPlan.totalProductDisplay}
                  </div>
                  <div className="text-[11px] text-[#3C4043]">{sprayPlan.perTankDisplay}</div>
                </div>
                <div>
                  <div className="text-[11px] font-medium text-[#3C4043]">Total Water &amp; Tanks</div>
                  <div className="font-mono text-2xl font-bold text-[#1E1F1F] tabular-nums mt-0.5">
                    {sprayPlan.totalWaterLiters} L
                  </div>
                  <div className="text-[11px] text-[#3C4043]">
                    {sprayPlan.fullTanks} full tank{sprayPlan.fullTanks === 1 ? '' : 's'}
                    {sprayPlan.partialTankLiters > 0
                      ? ` + ${sprayPlan.partialTankLiters} L (${sprayPlan.productPerPartialTank} ${sprayPlan.doseUnit})`
                      : ''}
                  </div>
                </div>
              </div>

              <div className="pt-3 border-t border-[#C9DCF7] flex items-center justify-between gap-3">
                <div className="inline-flex items-center gap-2 text-xs font-semibold text-[#1E1F1F]">
                  <Calendar className="h-4 w-4 text-[#006C61]" aria-hidden="true" />
                  <span>Earliest Safe Harvest Date</span>
                </div>
                <span
                  className="font-mono text-sm font-bold text-[#006C61] tabular-nums"
                  data-testid="spray-safe-harvest-date"
                >
                  {sprayPlan.safeHarvestDateIso ?? '—'}
                </span>
              </div>

              <ul className="space-y-1.5 pt-2 border-t border-[#C9DCF7] text-xs text-[#1E1F1F] leading-relaxed">
                {sprayPlan.safetyChecklist.map((tip, i) => (
                  <li key={i} className="flex items-start gap-2">
                    <CheckCircle2 className="h-3.5 w-3.5 text-[#006C61] shrink-0 mt-0.5" aria-hidden="true" />
                    <span>{tip}</span>
                  </li>
                ))}
              </ul>
            </div>
          </div>
        </section>
      </section>

      {/* Self-Hosted Model, PWA Install & Render Blueprint Section */}
      <DeployGuide />
    </div>
  );
};

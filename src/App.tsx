import React, { useCallback, useEffect, useRef, useState } from 'react';
import { BookOpen, Database, Download, Leaf, Stethoscope, Wrench } from 'lucide-react';
import { AgronomyTools } from './components/AgronomyTools';
import { CaptureWorkspace } from './components/CaptureWorkspace';
import { DatasetExplorer } from './components/DatasetExplorer';
import { OfflineIndicator } from './components/PWAInstallButton';
import { TaxonomyLab } from './components/TaxonomyLab';
import { CapturedLeafSample, reassignSampleClass, RetakePhotoItem } from './utils/datasetLogic';
import type { SprayPresetPrefill } from './data/sprayCalculator';
import {
  clearRetakeItems,
  deleteRetakeItemById,
  deleteSampleById,
  loadAllSamples,
  loadRetakeItems,
  loadSettings,
  replaceAllSamples,
  saveRetakeItem,
  saveSample,
  saveSettings,
} from './utils/storage';
import { exportDatasetZip } from './utils/zipExporter';

type ActiveTab = 'capture' | 'dataset' | 'taxonomy' | 'tools';

export default function App() {
  const initialSettings = useRef(loadSettings()).current;
  const [activeTab, setActiveTab] = useState<ActiveTab>('capture');
  const [libraryInitialMode, setLibraryInitialMode] = useState<'diseases' | 'crops'>('diseases');
  const [libraryInitialCrop, setLibraryInitialCrop] = useState<string | null>(null);
  const [sprayPrefill, setSprayPrefill] = useState<SprayPresetPrefill | null>(null);
  const [scope, setScope] = useState<string>(initialSettings.scope);
  const [mode, setMode] = useState<'precision' | 'fast'>(initialSettings.mode);
  const [targetPerClass, setTargetPerClass] = useState<number>(initialSettings.targetPerClass);
  const [lockedPlantCrop, setLockedPlantCrop] = useState<string | null>(initialSettings.lockedPlantCrop ?? null);
  const [samples, setSamples] = useState<CapturedLeafSample[]>([]);
  const [retakeItems, setRetakeItems] = useState<RetakePhotoItem[]>([]);
  const [selectedFolder, setSelectedFolder] = useState<{ cropId: string; diseaseId: string } | null>(null);
  const [isExporting, setIsExporting] = useState(false);

  const previousMultiScopeRef = useRef<string>(
    initialSettings.scope.startsWith('crop:') ? 'all_37' : initialSettings.scope
  );

  useEffect(() => {
    Promise.all([loadAllSamples(), loadRetakeItems()]).then(([loadedSamples, loadedRetakes]) => {
      setSamples(loadedSamples);
      setRetakeItems(loadedRetakes);
    });
  }, []);

  const handleScopeChange = useCallback((nextScope: string) => {
    setScope(nextScope);
    if (!nextScope.startsWith('crop:')) {
      previousMultiScopeRef.current = nextScope;
    }
    const nextLocked = nextScope.startsWith('crop:') ? nextScope.slice(5) : null;
    setLockedPlantCrop(nextLocked);
    saveSettings({ scope: nextScope, mode, targetPerClass, lockedPlantCrop: nextLocked });
  }, [mode, targetPerClass]);

  const handleLockPlantCrop = useCallback((cropId: string | null) => {
    if (cropId) {
      if (!scope.startsWith('crop:')) {
        previousMultiScopeRef.current = scope;
      }
      const nextScope = `crop:${cropId}`;
      setLockedPlantCrop(cropId);
      setScope(nextScope);
      saveSettings({ scope: nextScope, mode, targetPerClass, lockedPlantCrop: cropId });
    } else {
      const fallbackScope = previousMultiScopeRef.current || 'all_37';
      setLockedPlantCrop(null);
      setScope(fallbackScope);
      saveSettings({ scope: fallbackScope, mode, targetPerClass, lockedPlantCrop: null });
    }
  }, [mode, scope, targetPerClass]);

  const handleModeChange = useCallback((nextMode: 'precision' | 'fast') => {
    setMode(nextMode);
    saveSettings({ scope, mode: nextMode, targetPerClass, lockedPlantCrop });
  }, [lockedPlantCrop, scope, targetPerClass]);

  const handleTargetPerClassChange = useCallback((nextTarget: number) => {
    const safeTarget = Math.max(1, Math.min(5000, Math.round(nextTarget) || 50));
    setTargetPerClass(safeTarget);
    saveSettings({ scope, mode, targetPerClass: safeTarget, lockedPlantCrop });
  }, [lockedPlantCrop, mode, scope]);

  const handleAddSample = useCallback((sample: CapturedLeafSample) => {
    setSamples((prev) => [sample, ...prev]);
    saveSample(sample);
  }, []);

  const handleUpdateSample = useCallback((sampleId: string, patch: Partial<CapturedLeafSample>) => {
    setSamples((prev) =>
      prev.map((s) => {
        if (s.id !== sampleId) return s;
        const updated = { ...s, ...patch };
        saveSample(updated);
        return updated;
      })
    );
  }, []);

  const handleAddRetakeItem = useCallback((item: RetakePhotoItem) => {
    setRetakeItems((prev) => [item, ...prev]);
    saveRetakeItem(item);
  }, []);

  const handleRemoveRetakeItem = useCallback((id: string) => {
    setRetakeItems((prev) => prev.filter((r) => r.id !== id));
    deleteRetakeItemById(id);
  }, []);

  const handleClearRetakes = useCallback(() => {
    setRetakeItems([]);
    clearRetakeItems();
  }, []);

  const handleReassignSample = useCallback((sampleId: string, cropId: string, diseaseId: string) => {
    setSamples((prev) => {
      const updated = reassignSampleClass(prev, sampleId, cropId, diseaseId);
      const changed = updated.find((s) => s.id === sampleId);
      if (changed) {
        saveSample(changed);
      }
      return updated;
    });
  }, []);

  const handleDeleteSample = useCallback((sampleId: string) => {
    setSamples((prev) => prev.filter((s) => s.id !== sampleId));
    deleteSampleById(sampleId);
  }, []);

  const handleClearAll = useCallback(() => {
    setSamples([]);
    setRetakeItems([]);
    replaceAllSamples([]);
    clearRetakeItems();
    setSelectedFolder(null);
  }, []);

  const handleOpenFolder = useCallback((cropId: string, diseaseId: string) => {
    setSelectedFolder({ cropId, diseaseId });
    setActiveTab('dataset');
  }, []);

  const handleOpenLibrary = useCallback((viewMode: 'diseases' | 'crops' = 'diseases', cropId?: string | null) => {
    setLibraryInitialMode(viewMode);
    setLibraryInitialCrop(cropId ?? null);
    setActiveTab('taxonomy');
  }, []);

  const handleDiagnoseCrop = useCallback((cropId: string) => {
    handleLockPlantCrop(cropId);
    setActiveTab('capture');
  }, [handleLockPlantCrop]);

  const handleCalculateSprayMix = useCallback((prefill: SprayPresetPrefill) => {
    setSprayPrefill({ ...prefill });
    setActiveTab('tools');
  }, []);

  const handleExportZip = useCallback(async (journalReadyOnly = false) => {
    if (samples.length === 0 || isExporting) return;
    setIsExporting(true);
    try {
      const { blob, filename } = await exportDatasetZip(samples, scope, { journalReadyOnly });
      const url = URL.createObjectURL(blob);
      const a = document.createElement('a');
      a.href = url;
      a.download = filename;
      a.click();
      URL.revokeObjectURL(url);
    } finally {
      setIsExporting(false);
    }
  }, [isExporting, samples, scope]);

  return (
    <div className="min-h-screen bg-[#F5F6F7] text-[#1E1F1F] pb-20 md:pb-10">
      {/* Plantix-style Crisp White 3-Zone Top Navigation Bar */}
      <header className="sticky top-0 z-30 border-b border-[#E5E7EB] bg-white/95 backdrop-blur-sm">
        <div className="mx-auto max-w-[1400px] flex items-center justify-between gap-6 px-4 sm:px-6 h-14">
          <a
            href="#heal-crop"
            onClick={(e) => {
              e.preventDefault();
              setActiveTab('capture');
            }}
            className="inline-flex items-center gap-2 text-lg font-bold tracking-tight text-[#1E1F1F] whitespace-nowrap shrink-0"
          >
            <span className="inline-flex h-7 w-7 items-center justify-center rounded-lg bg-[#006C61] text-white shrink-0">
              <Leaf className="h-4 w-4" aria-hidden="true" />
            </span>
            <span>LeafGrid</span>
          </a>

          <nav className="hidden md:flex items-center gap-7 text-sm font-medium text-[#5F6368]" aria-label="Primary">
            <button
              type="button"
              onClick={() => setActiveTab('capture')}
              className={`h-14 border-b-2 transition-colors whitespace-nowrap shrink-0 ${
                activeTab === 'capture'
                  ? 'border-[#0158DA] text-[#0158DA] font-semibold'
                  : 'border-transparent hover:text-[#1E1F1F]'
              }`}
            >
              Heal Crop
            </button>
            <button
              type="button"
              onClick={() => handleOpenLibrary('diseases', null)}
              className={`h-14 border-b-2 transition-colors whitespace-nowrap shrink-0 ${
                activeTab === 'taxonomy'
                  ? 'border-[#0158DA] text-[#0158DA] font-semibold'
                  : 'border-transparent hover:text-[#1E1F1F]'
              }`}
            >
              Pests &amp; Diseases
            </button>
            <button
              type="button"
              onClick={() => setActiveTab('tools')}
              className={`h-14 border-b-2 transition-colors whitespace-nowrap shrink-0 ${
                activeTab === 'tools'
                  ? 'border-[#0158DA] text-[#0158DA] font-semibold'
                  : 'border-transparent hover:text-[#1E1F1F]'
              }`}
            >
              Crop Tools
            </button>
            <button
              type="button"
              onClick={() => {
                setSelectedFolder(null);
                setActiveTab('dataset');
              }}
              className={`h-14 border-b-2 transition-colors whitespace-nowrap shrink-0 tabular-nums ${
                activeTab === 'dataset'
                  ? 'border-[#0158DA] text-[#0158DA] font-semibold'
                  : 'border-transparent hover:text-[#1E1F1F]'
              }`}
            >
              Dataset ({samples.length})
            </button>
          </nav>

          <div className="flex items-center shrink-0">
            <button
              type="button"
              disabled={samples.length === 0 || isExporting}
              onClick={() => handleExportZip(false)}
              className="inline-flex items-center gap-2 rounded-lg bg-[#0158DA] px-4 py-2 text-xs font-semibold text-white hover:bg-[#0146B0] disabled:opacity-45 transition-colors whitespace-nowrap shrink-0 min-h-[38px]"
            >
              <Download className="h-3.5 w-3.5" aria-hidden="true" />
              <span>{isExporting ? 'Exporting…' : 'Export ZIP'}</span>
            </button>
          </div>
        </div>
      </header>

      <main>
        {activeTab === 'capture' && (
          <CaptureWorkspace
            scope={scope}
            onScopeChange={handleScopeChange}
            mode={mode}
            onModeChange={handleModeChange}
            targetPerClass={targetPerClass}
            onTargetPerClassChange={handleTargetPerClassChange}
            lockedPlantCrop={lockedPlantCrop}
            onLockPlantCrop={handleLockPlantCrop}
            samples={samples}
            retakeItems={retakeItems}
            onAddSample={handleAddSample}
            onUpdateSample={handleUpdateSample}
            onAddRetakeItem={handleAddRetakeItem}
            onRemoveRetakeItem={handleRemoveRetakeItem}
            onClearRetakes={handleClearRetakes}
            onReassignSample={handleReassignSample}
            onOpenFolder={handleOpenFolder}
            onOpenLibrary={handleOpenLibrary}
            onOpenTools={() => setActiveTab('tools')}
            onCalculateSprayMix={handleCalculateSprayMix}
          />
        )}

        {activeTab === 'dataset' && (
          <DatasetExplorer
            scope={scope}
            samples={samples}
            selectedFolder={selectedFolder}
            onSelectFolder={setSelectedFolder}
            onReassignSample={handleReassignSample}
            onUpdateSample={handleUpdateSample}
            onDeleteSample={handleDeleteSample}
            onClearAll={handleClearAll}
            onExportZip={handleExportZip}
            isExporting={isExporting}
          />
        )}

        {activeTab === 'taxonomy' && (
          <TaxonomyLab
            initialMode={libraryInitialMode}
            initialCropId={libraryInitialCrop}
            onDiagnoseCrop={handleDiagnoseCrop}
          />
        )}

        {activeTab === 'tools' && <AgronomyTools sprayPrefill={sprayPrefill} />}
      </main>

      {/* Mobile Bottom Thumb-Zone Navigation (60px + 56px header = 116px < 15% of 844px) */}
      <nav
        aria-label="Mobile Navigation"
        className="md:hidden fixed bottom-0 left-0 right-0 z-40 border-t border-[#E5E7EB] bg-white/95 backdrop-blur-md grid grid-cols-4 h-[60px]"
      >
        <button
          type="button"
          onClick={() => setActiveTab('capture')}
          className={`flex flex-col items-center justify-center gap-0.5 text-[11px] font-medium min-h-[44px] ${
            activeTab === 'capture' ? 'text-[#0158DA] font-semibold' : 'text-[#5F6368]'
          }`}
        >
          <Stethoscope className="h-5 w-5" aria-hidden="true" />
          <span>Heal Crop</span>
        </button>
        <button
          type="button"
          onClick={() => handleOpenLibrary('diseases', null)}
          className={`flex flex-col items-center justify-center gap-0.5 text-[11px] font-medium min-h-[44px] ${
            activeTab === 'taxonomy' ? 'text-[#0158DA] font-semibold' : 'text-[#5F6368]'
          }`}
        >
          <BookOpen className="h-5 w-5" aria-hidden="true" />
          <span>Library</span>
        </button>
        <button
          type="button"
          onClick={() => setActiveTab('tools')}
          className={`flex flex-col items-center justify-center gap-0.5 text-[11px] font-medium min-h-[44px] ${
            activeTab === 'tools' ? 'text-[#0158DA] font-semibold' : 'text-[#5F6368]'
          }`}
        >
          <Wrench className="h-5 w-5" aria-hidden="true" />
          <span>Tools</span>
        </button>
        <button
          type="button"
          onClick={() => {
            setSelectedFolder(null);
            setActiveTab('dataset');
          }}
          className={`flex flex-col items-center justify-center gap-0.5 text-[11px] font-medium min-h-[44px] ${
            activeTab === 'dataset' ? 'text-[#0158DA] font-semibold' : 'text-[#5F6368]'
          }`}
        >
          <Database className="h-5 w-5" aria-hidden="true" />
          <span>Dataset</span>
        </button>
      </nav>

      <OfflineIndicator />
    </div>
  );
}

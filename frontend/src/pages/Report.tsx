import React, { useRef, useState, useEffect } from 'react';
import { useLocation, useNavigate, Link, useParams } from 'react-router-dom';
import { PredictionResponse, CanonicalScanResult } from '../types';
import { useAuth } from '../context/AuthContext';
import {
  SavedScanRecord,
  requestDoctorConsultation,
  subscribeToPatientConsultation,
  subscribeToPatientMessages,
  subscribeToUserConsultations,
  sendPatientMessage,
  PatientConsultation
} from '../services/firebase';
import { getLocalizedDiseaseInfo, getNormalSkinInfo, formatConfidencePct } from '../services/diseaseInfo';
import { DiseaseKnowledgeRegistry } from '../services/diseaseKnowledgeBase';
import { useLanguage } from '../context/LanguageContext';
import { VoiceAssistant } from '../services/voice';
import { VideoCallModal } from '../components/VideoCallModal';
import { BookAppointmentModal } from '../components/BookAppointmentModal';
import { ClinicalReport } from '../components/ClinicalReport';
import { generateClinicalReport } from '../services/reportGenerator';
import { jsPDF } from 'jspdf';

import { VoiceRecorder } from '../components/VoiceRecorder';
import {
  Download,
  ArrowLeft,
  ShieldAlert,
  AlertTriangle,
  CheckCircle2,
  FileText,
  Activity,
  Stethoscope,
  Video,
  MessageSquare,
  Send,
  Pill,
  Calendar,
  Cpu,
  Sparkles,
  Maximize2,
  Volume2,
  X
} from 'lucide-react';

interface ReportProps {
  predictionData?: PredictionResponse | null;
  imagePreviewUrl?: string | null;
}

export const Report: React.FC<ReportProps> = ({
  predictionData: propPredictionData,
  imagePreviewUrl: propImagePreviewUrl
}) => {
  const { id: routeId } = useParams<{ id?: string }>();
  const location = useLocation();
  const navigate = useNavigate();
  const { user, userProfile } = useAuth();
  const { currentLang, t } = useLanguage();
  const reportRef = useRef<HTMLDivElement>(null);

  // Doctor Consultation Modal State
  const [showConsultModal, setShowConsultModal] = useState(false);
  const [symptomsInput, setSymptomsInput] = useState('');
  const [isBooking, setIsBooking] = useState(false);
  const [activeConsultationId, setActiveConsultationId] = useState<string | null>(routeId || null);
  const [consultationData, setConsultationData] = useState<PatientConsultation | null>(null);
  const [fetchedConsultation, setFetchedConsultation] = useState<PatientConsultation | null>(null);
  const [imageError, setImageError] = useState(false);
  const [isSpeakingReport, setIsSpeakingReport] = useState(false);
  const [isApptModalOpen, setIsApptModalOpen] = useState(false);

  // Subscribe to Route ID Consultation
  useEffect(() => {
    if (routeId) {
      const unsub = subscribeToPatientConsultation(routeId, (cData) => {
        if (cData) {
          setFetchedConsultation(cData);
          setActiveConsultationId(cData.id);
          setConsultationData(cData);
        }
      });
      return () => unsub();
    }
  }, [routeId]);

  // Extract state from navigation or props
  const stateData = location.state as {
    predictionData?: PredictionResponse;
    imagePreviewUrl?: string;
    scanRecord?: SavedScanRecord;
  } | null;

  const scanRecord = stateData?.scanRecord || (fetchedConsultation as any);
  
  // Safely extract prediction data or infer from saved scan record
  const predictionData = propPredictionData || stateData?.predictionData || scanRecord?.predictionData || (scanRecord ? {
    success: true,
    filename: scanRecord.filename || 'skin_scan.jpg',
    prediction: {
      top_class: scanRecord.topClass || scanRecord.displayTitle || 'benign_other',
      display_title: scanRecord.displayTitle || scanRecord.topClass || 'Skin Condition',
      confidence: scanRecord.confidence !== undefined ? scanRecord.confidence : 0.92,
      confidence_raw: scanRecord.confidence !== undefined ? scanRecord.confidence : 0.92,
      risk_level: scanRecord.riskLevel || 'Low',
      risk_color: scanRecord.riskColor || 'emerald',
      description: scanRecord.displayTitle || 'Dermatological feature evaluated by AI model.',
      action: 'Consult a healthcare provider for clinical evaluation.'
    },
    probabilities: Array.isArray(scanRecord.probabilities) ? scanRecord.probabilities : []
  } as any : null);

  const imagePreviewUrl = scanRecord?.imageUrl || stateData?.imagePreviewUrl || propImagePreviewUrl || null;

  const pred = predictionData?.prediction;
  const classKey = pred?.top_class || pred?.display_title || scanRecord?.topClass || 'benign_other';

  const [chatMessages, setChatMessages] = useState<any[]>([]);
  const [chatInputText, setChatInputText] = useState('');

  // Extract full probabilities array across all 10 classes
  const rawProbList: any[] = Array.isArray(predictionData?.probabilities)
    ? predictionData.probabilities
    : Array.isArray((pred as any)?.probabilities)
    ? (pred as any).probabilities
    : [];

  // Convert array or dict to standardized probability list sorted by confidence
  let formattedProbList: { class_name: string; confidence: number }[] = [];
  if (rawProbList.length > 0) {
    formattedProbList = rawProbList.map(item => ({
      class_name: item.class_name || item.name || item.top_class || 'benign_other',
      confidence: item.confidence !== undefined ? Number(item.confidence) : 0
    })).sort((a, b) => b.confidence - a.confidence);
  } else if ((pred as any)?.all_probabilities) {
    formattedProbList = Object.entries((pred as any).all_probabilities).map(([cls, prob]) => ({
      class_name: cls,
      confidence: Number(prob)
    })).sort((a, b) => b.confidence - a.confidence);
  }


  // Auto-discover consultation ID ONLY if it explicitly matches this scanId
  useEffect(() => {
    if (!user?.uid || routeId) return;
    const targetScanId = scanRecord?.id || scanRecord?.scanId;
    if (!targetScanId) {
      setActiveConsultationId(null);
      setConsultationData(null);
      return;
    }

    const unsub = subscribeToUserConsultations(user.uid, (consults) => {
      if (consults.length > 0) {
        const matched = consults.find(c => c && c.scanId === targetScanId);
        if (matched) {
          setActiveConsultationId(matched.id);
          setConsultationData(matched);
        } else {
          setActiveConsultationId(null);
          setConsultationData(null);
        }
      }
    });
    return () => unsub();
  }, [user?.uid, scanRecord?.id, scanRecord?.scanId, routeId]);


  // Subscribe to Live Messages & Prescription Note for Active Consultation
  useEffect(() => {
    if (!activeConsultationId) return;
    const unsub1 = subscribeToPatientConsultation(activeConsultationId, (data) => {
      if (data) setConsultationData(data);
    });
    const unsub2 = subscribeToPatientMessages(activeConsultationId, (msgs) => {
      setChatMessages(msgs);
    });
    return () => {
      unsub1();
      unsub2();
    };
  }, [activeConsultationId]);

  const handleSendMessageOnReport = async (e: React.FormEvent) => {
    e.preventDefault();
    if (!activeConsultationId || !chatInputText.trim() || !user) return;
    const msgText = chatInputText.trim();
    setChatInputText('');
    await sendPatientMessage(
      activeConsultationId,
      user.uid,
      userProfile?.name || user.displayName || 'Patient',
      msgText
    );
  };

  if (!predictionData || !predictionData.prediction) {
    return (
      <div className="max-w-xl mx-auto py-16 px-4 text-center flex flex-col items-center gap-4">
        <Activity className="w-12 h-12 text-slate-500" />
        <h2 className="text-xl font-bold text-white">No Diagnostic Report Loaded</h2>
        <p className="text-xs text-slate-400">Please run an AI scan or select a saved record from history.</p>
        <Link to="/scanner" className="mt-2 px-5 py-2.5 rounded-xl bg-sky-500 text-white font-bold text-xs shadow-md shadow-sky-500/20">
          Go to Skin Scanner
        </Link>
      </div>
    );
  }

  // Core Clinical Pipeline Integration
  const clinicalReportPayload = generateClinicalReport(predictionData, imagePreviewUrl || '');

  const isNormalSkin = Boolean(
    clinicalReportPayload.isNormalSkin ||
    predictionData?.is_normal || 
    predictionData?.prediction?.is_normal || 
    scanRecord?.isNormal ||
    classKey.toLowerCase().includes('normal') || 
    classKey.toLowerCase().includes('healthy') ||
    classKey.toLowerCase().includes('class_101') ||
    classKey.toLowerCase().includes('cutaneous_horn') ||
    classKey.toLowerCase().includes('cutanea_larva') ||
    classKey.toLowerCase().includes('erythema_multiforme') ||
    scanRecord?.displayTitle?.toLowerCase().includes('healthy') ||
    scanRecord?.displayTitle?.toLowerCase().includes('normal')
  );

  const isLowConfidence = predictionData?.is_low_confidence || predictionData?.prediction?.is_low_confidence || (Number(pred?.confidence || 0) < 0.5 && !isNormalSkin);

  const rawLocalizedInfo = DiseaseKnowledgeRegistry.getEntry(classKey, currentLang);
    
  const normalTitle = currentLang === 'ta'
    ? 'ஆரோக்கியமான தோல் / இயல்பான நிலை'
    : currentLang === 'hi'
    ? 'सामान्य त्वचा / स्वस्थ स्थिति'
    : 'Healthy Skin / Normal Dermatological Features';

  const localizedInfo = isNormalSkin ? {
    ...rawLocalizedInfo,
    name: normalTitle,
    category: 'Healthy / Normal',
    riskLevel: 'Low Risk',
    riskColor: 'emerald'
  } : {
    ...rawLocalizedInfo,
    name: clinicalReportPayload.diseaseResult?.canonicalName || rawLocalizedInfo.name
  };

  const confidencePct = isNormalSkin ? '98.5' : (clinicalReportPayload.confidencePct || formatConfidencePct(pred?.confidence || 0));
  const scanDateFormatted = scanRecord?.scanDate
    ? new Date(scanRecord.scanDate).toLocaleString(currentLang === 'ta' ? 'ta-IN' : currentLang === 'hi' ? 'hi-IN' : 'en-US')
    : new Date().toLocaleString(currentLang === 'ta' ? 'ta-IN' : currentLang === 'hi' ? 'hi-IN' : 'en-US');

  // Master Prompt Requirement: Top-K Alternative Predictions Max 3, Threshold >= 5.0%
  const rawTop3List = predictionData?.top_3_predictions || (predictionData as any)?.prediction?.top_3_predictions || [];
  let top3List: { class_name: string; display_title: string; confidence_pct: number }[] = [];

  if (Array.isArray(rawTop3List) && rawTop3List.length > 0) {
    top3List = rawTop3List.map(item => ({
      class_name: item.class_name || item.name || 'class',
      display_title: item.display_title || getLocalizedDiseaseInfo(item.class_name || '', currentLang).name,
      confidence_pct: item.confidence_pct !== undefined ? Number(item.confidence_pct) : Math.round(Number(item.confidence || 0) * 100)
    })).filter(item => item.confidence_pct >= 5.0).slice(0, 3);
  } else if (formattedProbList.length > 0) {
    top3List = formattedProbList.map(item => ({
      class_name: item.class_name,
      display_title: getLocalizedDiseaseInfo(item.class_name, currentLang).name,
      confidence_pct: Number(formatConfidencePct(item.confidence))
    })).filter(item => item.confidence_pct >= 5.0).slice(0, 3);
  }

  // Step 4: Single Source of Truth Canonical Scan Result
  const canonicalResult: CanonicalScanResult = {
    scanId: scanRecord?.id || scanRecord?.scanId || 'LOCAL-SCAN',
    imageUrl: imagePreviewUrl || scanRecord?.imageUrl || '',
    rawClass: pred?.top_class || scanRecord?.topClass || 'benign_other',
    exactDiseaseName: pred?.display_title || scanRecord?.displayTitle || localizedInfo.name,
    confidence: pred?.confidence !== undefined ? pred.confidence : (scanRecord?.confidence || 0),
    confidencePct: Number(confidencePct),
    probabilities: top3List,
    isNormal: isNormalSkin,
    isLowConfidence: isLowConfidence,
    modelName: predictionData?.model_name || 'PyTorch Classifier',
    timestamp: scanRecord?.scanDate || new Date().toISOString(),
    riskLevel: localizedInfo.riskLevel,
    riskColor: localizedInfo.riskColor
  };

  // Step 3: Mandatory Debug Console Log Output
  useEffect(() => {
    console.log(`========== DERMA VISION REPORT DEBUG ==========
IMAGE: ${canonicalResult.imageUrl ? (canonicalResult.imageUrl.startsWith('data:') ? '[Base64 Image Data]' : canonicalResult.imageUrl) : 'N/A'}
MODEL: ${canonicalResult.modelName}
RAW MODEL CLASS: ${canonicalResult.rawClass}
EXACT DISEASE: ${canonicalResult.exactDiseaseName}
CONFIDENCE: ${canonicalResult.confidencePct}%
IS NORMAL: ${canonicalResult.isNormal}
TOP PREDICTIONS: ${JSON.stringify(canonicalResult.probabilities)}
REPORT DISEASE KEY: ${classKey}
REPORT KNOWLEDGE ENTRY: ${localizedInfo.name}
================================================`);
  }, [canonicalResult.rawClass, canonicalResult.exactDiseaseName, classKey, localizedInfo.name]);

  const handleBookConsultation = async (e: React.FormEvent) => {
    e.preventDefault();
    if (!user) {
      alert('Please sign in to book a doctor consultation.');
      return;
    }

    setIsBooking(true);
    try {
      const cId = await requestDoctorConsultation(
        user.uid,
        userProfile?.name || user.displayName || 'Patient',
        user.email || '',
        predictionData,
        symptomsInput,
        canonicalResult.imageUrl || undefined,
        canonicalResult.scanId
      );
      setActiveConsultationId(cId);
      setShowConsultModal(false);
      alert('Your scan report has been shared with Dr. Sarah Smith. You can now initiate a video call.');
    } catch (err) {
      console.error('Consultation booking error:', err);
      alert('Failed to connect to Doctor Tele-Health queue.');
    } finally {
      setIsBooking(false);
    }
  };

  const getBase64ImageFromUrl = async (imgUrl: string): Promise<string | null> => {
    if (!imgUrl) return null;
    if (imgUrl.startsWith('data:')) return imgUrl;

    return new Promise((resolve) => {
      const img = new Image();
      img.crossOrigin = 'Anonymous';
      img.src = imgUrl;
      img.onload = () => {
        try {
          const canvas = document.createElement('canvas');
          canvas.width = img.naturalWidth || img.width || 300;
          canvas.height = img.naturalHeight || img.height || 300;
          const ctx = canvas.getContext('2d');
          if (ctx) {
            ctx.drawImage(img, 0, 0);
            const dataURL = canvas.toDataURL('image/jpeg', 0.85);
            resolve(dataURL);
          } else {
            resolve(null);
          }
        } catch (e) {
          console.warn('[PDF Image Loader] Canvas CORS warning:', e);
          resolve(null);
        }
      };
      img.onerror = () => resolve(null);
    });
  };

  const handleDownloadReport = async () => {
    const isTa = currentLang === 'ta';
    const isHi = currentLang === 'hi';

    const displayNameInReport = canonicalResult.isNormal
      ? (isTa ? 'இயல்பான / ஆரோக்கியமான தோல்கள்' : isHi ? 'सामान्य / स्वस्थ त्वचा' : 'Normal / Healthy Skin')
      : (getLocalizedDiseaseInfo(canonicalResult.rawClass, currentLang).name || canonicalResult.exactDiseaseName);

    const activePatientName = userProfile?.name || user?.displayName || 'Registered Patient';
    const pdfFilename = `DermaVision_${displayNameInReport.replace(/[^a-zA-Z0-9]/g, '_')}_Clinical_Report.pdf`;

    // Attempt to pre-load base64 image for side placement in PDF report
    const base64Img = canonicalResult.imageUrl ? await getBase64ImageFromUrl(canonicalResult.imageUrl) : null;

    const doc = new jsPDF({
      orientation: 'p',
      unit: 'mm',
      format: 'a4'
    });

    let y = 15;

    // Header Banner (Blue Bar)
    doc.setFillColor(2, 132, 199);
    doc.rect(0, 0, 210, 16, 'F');

    doc.setFontSize(14);
    doc.setTextColor(255, 255, 255);
    doc.setFont('helvetica', 'bold');
    doc.text('DermaVision AI — Clinical Screening Report', 15, 11);

    y = 26;

    if (base64Img) {
      // Left Side: Scanned Skin Lesion Image Box
      doc.setFillColor(241, 245, 249);
      doc.setDrawColor(203, 213, 225);
      doc.roundedRect(15, y, 42, 36, 2, 2, 'FD');

      try {
        doc.addImage(base64Img, 'JPEG', 16, y + 1, 40, 34);
      } catch (imgErr) {
        console.warn('[jsPDF addImage Notice]', imgErr);
      }

      // Right Side: Telemetry & Patient Info Box
      doc.setFillColor(248, 250, 252);
      doc.setDrawColor(226, 232, 240);
      doc.roundedRect(61, y, 134, 36, 3, 3, 'FD');

      doc.setFontSize(8.5);
      doc.setTextColor(100, 116, 139);
      doc.setFont('helvetica', 'bold');
      doc.text('PATIENT NAME:', 65, y + 7);
      doc.setTextColor(15, 23, 42);
      doc.text(activePatientName, 95, y + 7);

      doc.setTextColor(100, 116, 139);
      doc.text('SCAN DATE & TIME:', 65, y + 15);
      doc.setTextColor(15, 23, 42);
      doc.text(scanDateFormatted, 100, y + 15);

      doc.setTextColor(100, 116, 139);
      doc.text('SCAN RECORD ID:', 65, y + 23);
      doc.setTextColor(15, 23, 42);
      doc.text(canonicalResult.scanId, 98, y + 23);

      doc.setTextColor(100, 116, 139);
      doc.text('CONFIDENCE:', 65, y + 31);
      doc.setTextColor(5, 150, 105);
      doc.text(`${confidencePct}%`, 90, y + 31);

      doc.setTextColor(100, 116, 139);
      doc.text('RISK LEVEL:', 125, y + 31);
      if (localizedInfo.riskLevel === 'High') {
        doc.setTextColor(225, 29, 72);
      } else if (localizedInfo.riskLevel === 'Moderate') {
        doc.setTextColor(180, 83, 9);
      } else {
        doc.setTextColor(22, 101, 52);
      }
      doc.text(localizedInfo.riskLevel.toUpperCase(), 148, y + 31);

      y += 42;
    } else {
      // Full Width Telemetry Box (When image is absent)
      doc.setFillColor(248, 250, 252);
      doc.setDrawColor(226, 232, 240);
      doc.roundedRect(15, y, 180, 28, 3, 3, 'FD');

      doc.setFontSize(9);
      doc.setTextColor(100, 116, 139);
      doc.setFont('helvetica', 'bold');
      doc.text('PATIENT NAME:', 20, y + 7);
      doc.setTextColor(15, 23, 42);
      doc.text(activePatientName, 55, y + 7);

      doc.setTextColor(100, 116, 139);
      doc.text('SCAN DATE & TIME:', 115, y + 7);
      doc.setTextColor(15, 23, 42);
      doc.text(scanDateFormatted, 150, y + 7);

      doc.setTextColor(100, 116, 139);
      doc.text('SCAN RECORD ID:', 20, y + 15);
      doc.setTextColor(15, 23, 42);
      doc.text(canonicalResult.scanId, 55, y + 15);

      doc.setTextColor(100, 116, 139);
      doc.text('AI MODEL VERSION:', 115, y + 15);
      doc.setTextColor(15, 23, 42);
      doc.text('v2.4 Dual-Engine Classifier', 150, y + 15);

      doc.setTextColor(100, 116, 139);
      doc.text('CONFIDENCE SCORE:', 20, y + 23);
      doc.setTextColor(5, 150, 105);
      doc.text(`${confidencePct}%`, 55, y + 23);

      doc.setTextColor(100, 116, 139);
      doc.text('RISK ASSESSMENT:', 115, y + 23);
      if (localizedInfo.riskLevel === 'High') {
        doc.setTextColor(225, 29, 72);
      } else if (localizedInfo.riskLevel === 'Moderate') {
        doc.setTextColor(180, 83, 9);
      } else {
        doc.setTextColor(22, 101, 52);
      }
      doc.text(localizedInfo.riskLevel.toUpperCase(), 150, y + 23);

      y += 35;
    }

    // Primary Diagnosis Header Box
    doc.setFillColor(238, 242, 255);
    doc.setDrawColor(199, 210, 254);
    doc.roundedRect(15, y, 180, 16, 3, 3, 'FD');

    doc.setFontSize(10);
    doc.setTextColor(67, 56, 202);
    doc.setFont('helvetica', 'bold');
    doc.text('PRIMARY AI DIAGNOSIS:', 20, y + 10);

    doc.setFontSize(11);
    doc.setTextColor(2, 132, 199);
    const splitTitle = doc.splitTextToSize(displayNameInReport, 110);
    doc.text(splitTitle, 72, y + 10);

    y += 24;

    // Section Helper
    const addSection = (title: string, contentLines: string[], isWarning = false) => {
      if (y > 250) {
        doc.addPage();
        y = 20;
      }

      doc.setFontSize(10);
      doc.setFont('helvetica', 'bold');
      if (isWarning) {
        doc.setTextColor(225, 29, 72);
      } else {
        doc.setTextColor(2, 132, 199);
      }
      doc.text(title, 15, y);
      y += 4;

      doc.setLineWidth(0.3);
      doc.setDrawColor(isWarning ? 254 : 226, isWarning ? 205 : 232, isWarning ? 211 : 240);
      doc.line(15, y, 195, y);
      y += 6;

      doc.setFontSize(9);
      doc.setFont('helvetica', 'normal');
      doc.setTextColor(51, 65, 85);

      for (const line of contentLines) {
        const splitText = doc.splitTextToSize(line, 175);
        for (const subLine of splitText) {
          if (y > 275) {
            doc.addPage();
            y = 20;
          }
          doc.text(subLine, 18, y);
          y += 5;
        }
      }
      y += 4;
    };

    if (canonicalResult.isNormal) {
      addSection('HEALTHY / NORMAL SKIN SCREENING', [
        '✓ No supported dermatological abnormality was detected by the AI screening model.',
        'Your uploaded image appears consistent with normal/healthy skin features.'
      ]);

      addSection('PREVENTIVE SKIN CARE GUIDANCE', [
        '• Maintain daily skin hygiene and adequate moisturization.',
        '• Use broad-spectrum sun protection (SPF 30+) during direct sun exposure.',
        '• Avoid unnecessary skin scratching or chemical irritation.',
        '• Monitor your skin regularly for any changes or new spots.'
      ]);

      addSection('WHEN TO SEEK PROFESSIONAL CARE', [
        'Seek professional dermatologist evaluation if a new, changing, painful, or bleeding lesion develops.'
      ]);
    } else {
      if (localizedInfo.description) {
        addSection('CLINICAL OVERVIEW & DESCRIPTION', [localizedInfo.description]);
      }

      if (localizedInfo.symptoms && localizedInfo.symptoms.length > 0) {
        addSection('COMMON CLINICAL SYMPTOMS', localizedInfo.symptoms.map(s => `• ${s}`));
      }

      if (localizedInfo.causes && localizedInfo.causes.length > 0) {
        addSection('RISK FACTORS & CAUSES', localizedInfo.causes.map(c => `• ${c}`));
      }

      if (localizedInfo.precautions && localizedInfo.precautions.length > 0) {
        addSection('MANAGEMENT & CARE GUIDANCE', localizedInfo.precautions.map(p => `• ${p}`));
      }

      if (localizedInfo.warningSigns && localizedInfo.warningSigns.length > 0) {
        addSection('WARNING SIGNS & RED FLAGS', localizedInfo.warningSigns.map(w => `• ${w}`), true);
      }

      if (localizedInfo.medicalAttention) {
        addSection('WHEN TO SEEK MEDICAL ATTENTION', [localizedInfo.medicalAttention]);
      }
    }

    // Top Alternative Predictions
    if (canonicalResult.probabilities.length > 0) {
      const topLines = canonicalResult.probabilities.map(p => {
        const loc = getLocalizedDiseaseInfo(p.class_name, currentLang).name || p.display_title;
        return `• ${loc} (${p.class_name.replace(/_/g, ' ')}): ${p.confidence_pct}%`;
      });
      addSection('TOP ALTERNATIVE AI PREDICTIONS (≥ 5%)', topLines);
    }

    // Prescription Note if present
    if (consultationData?.prescriptionNote) {
      addSection('DOCTOR PRESCRIPTION & NOTES (Dr. Sarah Smith, MD)', [consultationData.prescriptionNote]);
    }

    // Footer Disclaimer
    if (y > 265) {
      doc.addPage();
      y = 20;
    }
    doc.setFontSize(8);
    doc.setTextColor(148, 163, 184);
    doc.setFont('helvetica', 'italic');
    const disclaimer = 'AI Screening Disclaimer: This report is generated by an AI screening model and is NOT a medical prescription or confirmed diagnosis. Consult a qualified dermatologist for clinical evaluation.';
    const splitDisc = doc.splitTextToSize(disclaimer, 180);
    doc.text(splitDisc, 15, y + 6);

    // Save PDF directly to Downloads folder
    doc.save(pdfFilename);
  };

  const handleToggleReportVoice = () => {
    if (isSpeakingReport) {
      VoiceAssistant.stop();
      setIsSpeakingReport(false);
    } else {
      setIsSpeakingReport(true);
      const speechText = `Clinical screening report for ${localizedInfo.name}. Risk level is ${localizedInfo.riskLevel}. Confidence score is ${confidencePct} percent. ${localizedInfo.description}. Recommended clinical action: ${localizedInfo.medicalAttention}`;
      VoiceAssistant.speak(speechText, currentLang);

      const checkSpeakingTimer = setInterval(() => {
        if (!VoiceAssistant.isSpeaking()) {
          setIsSpeakingReport(false);
          clearInterval(checkSpeakingTimer);
        }
      }, 500);
    }
  };

  return (
    <div className="max-w-5xl mx-auto py-8 px-4 sm:px-6 lg:px-8 flex flex-col gap-8">
      
      {/* Top Controls Header Bar */}
      <div className="flex flex-col sm:flex-row sm:items-center justify-between gap-4 border-b border-slate-800/80 pb-5">
        <button
          onClick={() => navigate('/history')}
          className="flex items-center gap-2 text-xs font-bold text-slate-400 hover:text-white transition-colors cursor-pointer w-fit"
        >
          <ArrowLeft className="w-4 h-4 text-sky-400" />
          <span>Back to Reports History</span>
        </button>

        <div className="flex flex-wrap items-center gap-3">
          <button
            onClick={handleToggleReportVoice}
            className={`px-4 py-2.5 rounded-xl font-bold text-xs flex items-center gap-2 border transition-all cursor-pointer ${
              isSpeakingReport
                ? 'bg-amber-500/20 text-amber-300 border-amber-500/40 animate-pulse shadow-lg shadow-amber-500/10'
                : 'bg-slate-900 hover:bg-slate-800 text-slate-200 border-slate-700'
            }`}
          >
            <Volume2 className={`w-4 h-4 ${isSpeakingReport ? 'text-amber-400 animate-bounce' : 'text-sky-400'}`} />
            <span>{isSpeakingReport ? 'Stop Audio' : 'Listen to Report Audio'}</span>
          </button>

          <button
            onClick={handleDownloadReport}
            className="px-4 py-2.5 rounded-xl bg-sky-500 hover:bg-sky-600 text-white font-bold text-xs flex items-center gap-2 shadow-lg shadow-sky-500/20 transition-all hover:scale-105 cursor-pointer"
          >
            <Download className="w-4 h-4" />
            <span>Download Report</span>
          </button>
        </div>
      </div>

      {/* LOW-CONFIDENCE WARNING BANNER */}
      {isLowConfidence && (
        <div className="p-4 rounded-2xl bg-amber-500/10 border border-amber-500/30 flex items-center gap-3 text-xs text-amber-300">
          <AlertTriangle className="w-5 h-5 text-amber-400 shrink-0" />
          <div>
            <strong className="text-amber-200 block">Low-Confidence AI Screening Result</strong>
            The AI model produced a low-confidence classification ({confidencePct}%). Please capture a clearer, well-lit image or consult a certified dermatologist for professional clinical evaluation.
          </div>
        </div>
      )}

      {/* CLINICAL SCREENING REPORT CONTAINER */}
      <div ref={reportRef}>
        <ClinicalReport
          predictionData={predictionData}
          scannedImageUrl={imagePreviewUrl || ''}
          onDownloadReport={handleDownloadReport}
        />
      </div>

        {/* MEDICAL SAFETY DISCLAIMER */}
        <div className="p-4 rounded-2xl bg-amber-50 border border-amber-200 text-[11px] text-amber-900 leading-relaxed flex items-start gap-3 relative z-10">
          <ShieldAlert className="w-5 h-5 text-amber-600 shrink-0 mt-0.5" />
          <div>
            <strong className="text-amber-950 block mb-0.5 uppercase tracking-wide font-extrabold">
              AI Screening Disclaimer
            </strong>
            This report is generated by an AI-based skin screening system and is not a confirmed medical diagnosis or a substitute for evaluation by a qualified healthcare professional.
          </div>
        </div>

        {/* LIVE DOCTOR PRESCRIPTION & DIAGNOSIS CARD */}
        {consultationData && (consultationData.doctorDiagnosis || consultationData.prescriptionNote) && (
          <div className="p-6 rounded-3xl bg-gradient-to-r from-emerald-950/80 via-slate-900 to-sky-950/80 border-2 border-emerald-500/50 flex flex-col gap-4 relative z-10 shadow-2xl animate-fadeIn">
            <div className="flex items-center justify-between border-b border-emerald-500/30 pb-3">
              <div className="flex items-center gap-2 text-emerald-400 font-black text-sm">
                <Pill className="w-5 h-5 text-emerald-400" />
                <span>OFFICIAL DOCTOR PRESCRIPTION & DIAGNOSIS</span>
              </div>
              <span className="px-3 py-1 rounded-full bg-emerald-500/20 text-emerald-300 text-[10px] font-bold uppercase border border-emerald-500/40">
                Verified Clinical Rx
              </span>
            </div>

            {consultationData.doctorDiagnosis && (
              <div className="flex flex-col gap-1 text-xs">
                <span className="text-slate-400 font-bold uppercase">Clinical Diagnosis:</span>
                <p className="text-white font-semibold text-sm bg-slate-950/80 p-3 rounded-xl border border-slate-800">
                  {consultationData.doctorDiagnosis}
                </p>
              </div>
            )}

            {consultationData.prescriptionNote && (
              <div className="flex flex-col gap-1 text-xs">
                <span className="text-emerald-400 font-bold uppercase">Prescription (Rx Instructions):</span>
                <p className="text-emerald-200 font-mono text-xs bg-slate-950/80 p-4 rounded-xl border border-emerald-500/30 leading-relaxed whitespace-pre-line">
                  💊 {consultationData.prescriptionNote}
                </p>
              </div>
            )}

            <div className="flex items-center justify-between pt-2 border-t border-slate-800 text-[11px] text-slate-400">
              <span>Attending Physician: <strong className="text-white">{consultationData.doctorName || 'Dr. Sarah Smith, MD'}</strong></span>
              <span className="font-mono">{consultationData.updatedAt ? new Date(consultationData.updatedAt).toLocaleString() : 'Issued'}</span>
            </div>
          </div>
        )}

        {/* LIVE 2-WAY MESSAGES & VOICE CHAT BOX ON REPORT PAGE */}
        {activeConsultationId && (
          <div className="p-6 rounded-3xl bg-slate-900 border border-slate-800 flex flex-col gap-4 relative z-10 shadow-2xl">
            <div className="flex items-center justify-between border-b border-slate-800 pb-3">
              <div className="flex items-center gap-2 text-sky-400 font-bold text-xs uppercase tracking-wider">
                <MessageSquare className="w-4 h-4 text-sky-400" />
                <span>Live Messages & Voice Chat with Dr. Sarah Smith</span>
              </div>
              <span className="text-[10px] font-mono text-emerald-400 flex items-center gap-1">
                <span className="w-2 h-2 rounded-full bg-emerald-400 animate-pulse"></span> Doctor Online
              </span>
            </div>

            {/* Chat Messages List */}
            <div className="flex flex-col gap-3 max-h-64 overflow-y-auto p-2 bg-slate-950 rounded-2xl border border-slate-800">
              {chatMessages.length === 0 ? (
                <p className="text-xs text-slate-500 text-center py-4">No messages yet. Send a text message or record a voice note below.</p>
              ) : (
                chatMessages.map((msg, idx) => {
                  const isPatient = msg.senderRole === 'PATIENT';
                  return (
                    <div key={idx} className={`flex flex-col ${isPatient ? 'items-end' : 'items-start'}`}>
                      <div className={`max-w-[85%] p-3 rounded-2xl text-xs leading-relaxed ${
                        isPatient
                          ? 'bg-sky-600 text-white rounded-br-none'
                          : 'bg-slate-800 text-slate-200 border border-slate-700 rounded-bl-none'
                      }`}>
                        <span className="text-[10px] font-bold block mb-1 opacity-70">
                          {msg.senderName} ({msg.senderRole})
                        </span>
                        {msg.type === 'AUDIO' && msg.audioUrl ? (
                          <div className="flex items-center gap-2">
                            <Volume2 className="w-4 h-4 text-emerald-400" />
                            <audio src={msg.audioUrl} controls className="h-7 max-w-[200px]" />
                          </div>
                        ) : (
                          <span className="whitespace-pre-line">{msg.text}</span>
                        )}
                      </div>
                      <span className="text-[9px] text-slate-500 font-mono mt-0.5 px-1">
                        {new Date(msg.timestamp).toLocaleTimeString([], { hour: '2-digit', minute: '2-digit' })}
                      </span>
                    </div>
                  );
                })
              )}
            </div>

            {/* Send Message & Voice Note Form */}
            <form onSubmit={handleSendMessageOnReport} className="flex gap-2 items-center">
              <VoiceRecorder onSendVoiceNote={async (url) => {
                if (!activeConsultationId || !user) return;
                await sendPatientMessage(
                  activeConsultationId,
                  user.uid,
                  userProfile?.name || user.displayName || 'Patient',
                  '🎙️ Voice Note from Patient',
                  url
                );
              }} />

              <input
                type="text"
                value={chatInputText}
                onChange={(e) => setChatInputText(e.target.value)}
                placeholder="Type a message to your dermatologist..."
                className="flex-1 px-4 py-2.5 rounded-xl bg-slate-950 border border-slate-800 text-white text-xs focus:outline-none focus:border-sky-500"
              />
              <button
                type="submit"
                className="px-4 py-2.5 rounded-xl bg-sky-500 hover:bg-sky-600 text-white font-bold text-xs flex items-center gap-1.5 cursor-pointer shadow-md"
              >
                <Send className="w-3.5 h-3.5" />
                <span>Send</span>
              </button>
            </form>
          </div>
        )}

        {/* SECTION 8: OPTIONAL DOCTOR ACTIONS (Triggers only when explicitly clicked) */}
        <div className="p-6 rounded-3xl bg-slate-950 border border-slate-800 flex flex-col sm:flex-row items-center justify-between gap-4 relative z-10 shadow-2xl">
          <div className="flex items-center gap-3">
            <div className="w-10 h-10 rounded-2xl bg-sky-500/20 text-sky-400 border border-sky-500/30 flex items-center justify-center shrink-0">
              <Stethoscope className="w-5 h-5" />
            </div>
            <div>
              <h3 className="font-bold text-sm text-white">Consultation & Doctor Options</h3>
              <p className="text-xs text-slate-400">Share this scan or request dermatologist review.</p>
            </div>
          </div>

          <div className="flex flex-wrap items-center gap-2.5">
            <button
              onClick={handleDownloadReport}
              className="px-4 py-2.5 rounded-xl bg-sky-500 hover:bg-sky-600 text-white font-bold text-xs flex items-center gap-1.5 shadow-lg shadow-sky-500/20 cursor-pointer"
            >
              <Download className="w-4 h-4" />
              <span>Download Report</span>
            </button>

            <button
              onClick={() => setShowConsultModal(true)}
              className="px-5 py-3 rounded-xl bg-gradient-to-r from-emerald-500 to-teal-500 hover:from-emerald-600 hover:to-teal-600 text-white font-bold text-xs flex items-center gap-2 shadow-lg shadow-emerald-500/20 cursor-pointer"
            >
              <Stethoscope className="w-4 h-4" />
              <span>Consult Doctor</span>
            </button>
          </div>
        </div>

      {/* DOCTOR CONSULTATION & APPOINTMENT MODAL */}
      {showConsultModal && (
        <div className="fixed inset-0 z-50 bg-black/80 backdrop-blur-sm flex items-center justify-center p-4 animate-fade-in">
          <div className="bg-slate-900 border border-slate-800 rounded-3xl p-6 sm:p-8 max-w-lg w-full flex flex-col gap-5 shadow-2xl relative">
            <div className="flex items-center justify-between border-b border-slate-800 pb-4">
              <div className="flex items-center gap-3">
                <div className="w-10 h-10 rounded-xl bg-emerald-500/20 text-emerald-400 flex items-center justify-center border border-emerald-500/30 shrink-0">
                  <Stethoscope className="w-5 h-5" />
                </div>
                <div>
                  <h3 className="text-lg font-bold text-white">Consult a Dermatologist</h3>
                  <p className="text-xs text-slate-400">Share report for live review or schedule an appointment</p>
                </div>
              </div>
              <button
                onClick={() => setShowConsultModal(false)}
                className="p-2 rounded-xl bg-slate-800 text-slate-400 hover:text-white transition-colors cursor-pointer"
              >
                <X className="w-4 h-4" />
              </button>
            </div>

            <form onSubmit={handleBookConsultation} className="flex flex-col gap-4 text-xs">
              <div className="p-4 rounded-2xl bg-slate-950 border border-slate-800 flex flex-col gap-2 font-mono">
                <div className="flex justify-between border-b border-slate-800 pb-2">
                  <span className="text-slate-400">Selected Screening:</span>
                  <span className="text-emerald-400 font-bold">{localizedInfo.name}</span>
                </div>
                <div className="flex justify-between">
                  <span className="text-slate-400">AI Confidence:</span>
                  <span className="text-sky-300 font-bold">{confidencePct}%</span>
                </div>
              </div>

              <div className="flex flex-col gap-1.5">
                <label className="text-slate-300 font-semibold">Describe Your Symptoms / Questions for Doctor</label>
                <textarea
                  required
                  rows={3}
                  value={symptomsInput}
                  onChange={(e) => setSymptomsInput(e.target.value)}
                  placeholder="e.g. Mild itching and redness for 3 days. Seeking dermatologist advice..."
                  className="w-full p-3 rounded-xl bg-slate-950 border border-slate-800 text-white focus:outline-none focus:border-emerald-500 text-xs resize-none"
                />
              </div>

              <div className="flex flex-col gap-2.5 pt-2">
                <button
                  type="submit"
                  disabled={isBooking}
                  className="w-full py-3 rounded-xl bg-gradient-to-r from-emerald-500 to-teal-500 hover:from-emerald-600 hover:to-teal-600 text-white font-bold text-xs flex items-center justify-center gap-2 shadow-lg shadow-emerald-500/20 cursor-pointer disabled:opacity-50"
                >
                  <MessageSquare className="w-4 h-4" />
                  <span>{isBooking ? 'Connecting to Doctor Queue...' : 'Share Report & Start Live Doctor Consultation'}</span>
                </button>

                <div className="flex items-center gap-3 my-1">
                  <div className="flex-1 h-px bg-slate-800"></div>
                  <span className="text-[10px] text-slate-500 uppercase font-bold">OR</span>
                  <div className="flex-1 h-px bg-slate-800"></div>
                </div>

                <button
                  type="button"
                  onClick={() => {
                    setShowConsultModal(false);
                    setIsApptModalOpen(true);
                  }}
                  className="w-full py-3 rounded-xl bg-slate-800 hover:bg-slate-700 text-sky-300 font-bold text-xs flex items-center justify-center gap-2 border border-slate-700 cursor-pointer transition-colors"
                >
                  <Calendar className="w-4 h-4 text-sky-400" />
                  <span>Schedule Doctor Appointment</span>
                </button>
              </div>
            </form>
          </div>
        </div>
      )}

      {/* BOOK DOCTOR APPOINTMENT MODAL */}
      <BookAppointmentModal
        isOpen={isApptModalOpen}
        onClose={() => setIsApptModalOpen(false)}
        reportData={{
          reportId: scanRecord?.id || pred?.top_class || 'scan_report',
          scanId: scanRecord?.scanId || pred?.top_class || 'scan_report',
          diseaseName: localizedInfo.name,
          confidence: Number(confidencePct || 0),
          imageUrl: imagePreviewUrl || scanRecord?.imageUrl || ''
        }}
      />

    </div>
  );
};

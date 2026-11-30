import { useState } from 'react';
import { ActivityIndicator, Alert, Image, SafeAreaView, ScrollView, StatusBar, StyleSheet, Text, TouchableOpacity, View } from 'react-native';
import * as ImagePicker from 'expo-image-picker';

const API_URL = process.env.EXPO_PUBLIC_API_URL || 'http://172.20.10.9:8000';

type Prediction = { label: string; confidence: number };

export default function App() {
  const [imageUri, setImageUri] = useState<string | null>(null);
  const [prediction, setPrediction] = useState<Prediction | null>(null);
  const [loading, setLoading] = useState(false);

  const analyzeImage = async (asset: ImagePicker.ImagePickerAsset) => {
    setImageUri(asset.uri);
    setPrediction(null);
    setLoading(true);
    const mimeType = asset.mimeType || 'image/jpeg';
    const extension = mimeType.includes('heic') ? 'heic'
      : mimeType.includes('heif') ? 'heif'
      : mimeType.includes('png') ? 'png'
      : 'jpg';
    const form = new FormData();
    form.append('file', { uri: asset.uri, name: `juice.${extension}`, type: mimeType } as any);

    try {
      const response = await fetch(`${API_URL}/predict`, { method: 'POST', body: form });
      const data = await response.json();
      if (!response.ok) throw new Error(data.detail || 'Prediction failed');
      setPrediction({ label: data.label, confidence: data.confidence });
    } catch (error) {
      Alert.alert('Unable to analyze', error instanceof Error ? error.message : 'Check that the API server is running.');
    } finally {
      setLoading(false);
    }
  };

  const takePhoto = async () => {
    const permission = await ImagePicker.requestCameraPermissionsAsync();
    if (!permission.granted) return Alert.alert('Camera access needed', 'Allow camera access to scan a drink.');
    const result = await ImagePicker.launchCameraAsync({ mediaTypes: ['images'], quality: 0.85, allowsEditing: true, aspect: [1, 1] });
    if (!result.canceled) await analyzeImage(result.assets[0]);
  };

  const choosePhoto = async () => {
    const permission = await ImagePicker.requestMediaLibraryPermissionsAsync();
    if (!permission.granted) return Alert.alert('Photos access needed', 'Allow photo access to choose an image.');
    const result = await ImagePicker.launchImageLibraryAsync({ mediaTypes: ['images'], quality: 0.85, allowsEditing: true, aspect: [1, 1] });
    if (!result.canceled) await analyzeImage(result.assets[0]);
  };

  const reset = () => { setImageUri(null); setPrediction(null); };

  return (
    <SafeAreaView style={styles.safeArea}>
      <StatusBar barStyle="dark-content" />
      <ScrollView contentContainerStyle={styles.scroll} showsVerticalScrollIndicator={false}>
        <View style={styles.header}><View style={styles.brandMark}><Text style={styles.brandIcon}>J</Text></View><Text style={styles.brandName}>Juice AI</Text></View>
        <View style={styles.hero}>
          <Text style={styles.eyebrow}>DRINK ANALYSIS</Text>
          <Text style={styles.title}>Know what's in{`\n`}your glass</Text>
          <Text style={styles.subtitle}>Scan a juice image to identify its fruit and composition.</Text>
        </View>

        <View style={styles.previewCard}>
          {imageUri ? <Image source={{ uri: imageUri }} style={styles.preview} resizeMode="cover" /> : (
            <View style={styles.emptyPreview}><View style={styles.glassIcon}><View style={styles.glassFill} /></View><Text style={styles.emptyText}>Your drink photo appears here</Text></View>
          )}
        </View>

        {loading && <View style={styles.loadingCard}><ActivityIndicator color="#24583A" /><Text style={styles.loadingText}>Analyzing drink...</Text></View>}

        {prediction && !loading && (
          <View style={styles.resultCard}>
            <Text style={styles.resultLabel}>PRIMARY PREDICTION</Text>
            <Text style={styles.resultName}>{prediction.label}</Text>
            <View style={styles.confidenceRow}><Text style={styles.confidenceText}>Confidence</Text><Text style={styles.confidenceValue}>{(prediction.confidence * 100).toFixed(1)}%</Text></View>
            <View style={styles.track}><View style={[styles.fill, { width: `${prediction.confidence * 100}%` }]} /></View>
          </View>
        )}

        <View style={styles.actions}>
          <TouchableOpacity style={styles.primaryButton} onPress={takePhoto} disabled={loading} activeOpacity={0.85}><Text style={styles.primaryButtonText}>Take a photo</Text></TouchableOpacity>
          <TouchableOpacity style={styles.secondaryButton} onPress={choosePhoto} disabled={loading} activeOpacity={0.85}><Text style={styles.secondaryButtonText}>Choose from gallery</Text></TouchableOpacity>
          {imageUri && <TouchableOpacity style={styles.resetButton} onPress={reset}><Text style={styles.resetText}>Clear image</Text></TouchableOpacity>}
        </View>
      </ScrollView>
    </SafeAreaView>
  );
}

const styles = StyleSheet.create({
  safeArea: { flex: 1, backgroundColor: '#F6F8F5' }, scroll: { paddingHorizontal: 22, paddingBottom: 36 },
  header: { height: 68, flexDirection: 'row', alignItems: 'center', gap: 10 }, brandMark: { width: 36, height: 36, borderRadius: 11, backgroundColor: '#1E5A39', alignItems: 'center', justifyContent: 'center' }, brandIcon: { color: '#FFF', fontSize: 18, fontWeight: '800' }, brandName: { color: '#1A2B20', fontSize: 18, fontWeight: '800' },
  hero: { paddingTop: 10, paddingBottom: 20 }, eyebrow: { color: '#718277', fontSize: 12, fontWeight: '800', letterSpacing: 1.8, marginBottom: 8 }, title: { color: '#17281D', fontSize: 38, lineHeight: 43, fontWeight: '800', letterSpacing: -1.2 }, subtitle: { color: '#718077', fontSize: 15, lineHeight: 22, marginTop: 10, maxWidth: 330 },
  previewCard: { height: 290, borderRadius: 28, backgroundColor: '#EDF2EC', overflow: 'hidden', borderWidth: 1, borderColor: '#DFE7DF' }, preview: { width: '100%', height: '100%' }, emptyPreview: { flex: 1, alignItems: 'center', justifyContent: 'center' }, glassIcon: { width: 76, height: 96, borderWidth: 3, borderTopWidth: 7, borderColor: '#B2C1B5', borderRadius: 8, borderTopLeftRadius: 4, borderTopRightRadius: 4, overflow: 'hidden' }, glassFill: { position: 'absolute', left: 5, right: 5, bottom: 5, height: 48, borderRadius: 5, backgroundColor: '#AFCDB5' }, emptyText: { color: '#87958C', fontSize: 13, marginTop: 18 },
  loadingCard: { marginTop: 14, height: 58, borderRadius: 18, backgroundColor: '#EAF0EA', alignItems: 'center', justifyContent: 'center', flexDirection: 'row', gap: 10 }, loadingText: { color: '#526257', fontWeight: '700' },
  resultCard: { marginTop: 14, backgroundColor: '#FFFFFF', borderRadius: 22, padding: 20, borderWidth: 1, borderColor: '#E5EBE6' }, resultLabel: { color: '#87938B', fontSize: 11, fontWeight: '800', letterSpacing: 1.3 }, resultName: { color: '#204D32', fontSize: 24, lineHeight: 30, fontWeight: '800', marginTop: 7, marginBottom: 14 }, confidenceRow: { flexDirection: 'row', justifyContent: 'space-between', alignItems: 'center' }, confidenceText: { color: '#728078', fontSize: 13 }, confidenceValue: { color: '#1D623C', fontSize: 15, fontWeight: '800' }, track: { height: 7, backgroundColor: '#E7EEE8', borderRadius: 99, marginTop: 8, overflow: 'hidden' }, fill: { height: '100%', backgroundColor: '#2D754A', borderRadius: 99 },
  actions: { marginTop: 18, gap: 10 }, primaryButton: { height: 56, borderRadius: 18, backgroundColor: '#205D3A', alignItems: 'center', justifyContent: 'center' }, primaryButtonText: { color: '#FFFFFF', fontSize: 16, fontWeight: '800' }, secondaryButton: { height: 56, borderRadius: 18, borderWidth: 1.5, borderColor: '#CBD8CE', backgroundColor: '#FAFCF9', alignItems: 'center', justifyContent: 'center' }, secondaryButtonText: { color: '#355744', fontSize: 16, fontWeight: '800' }, resetButton: { height: 38, alignItems: 'center', justifyContent: 'center' }, resetText: { color: '#7D8B82', fontSize: 13, fontWeight: '700' },
});

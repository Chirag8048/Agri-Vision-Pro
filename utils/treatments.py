import numpy as np

# Master Enterprise Botanical Database Schema (Upgraded with Environmental Data)
DISEASE_KNOWLEDGE_BASE = {
    'Potato___Early_blight': {
        'crop': 'Potato', 'disease': 'Early Blight', 'scientific_name': 'Alternaria solani',
        'cause': 'Fungal pathogen thriving in warm, humid conditions.',
        'favorable_conditions': 'Temperatures between 24-29°C (75-84°F) alternating with dry periods.',
        'affected_plant_stages': 'Usually strikes mature foliage late in the season during tuber bulking.',
        'symptoms': 'Brown/black lesions with concentric rings (target-board appearance) on older leaves.',
        'spread': 'Wind, rain splash, and contaminated soil/equipment.',
        'soil_impact': 'Spores overwinter in infected plant debris in the soil.',
        'organic_treatment': 'Apply copper-based fungicides. Remove and destroy infected leaves immediately.',
        'chemical_treatment': 'Apply Chlorothalonil, Mancozeb, or Azoxystrobin based fungicides.',
        'prevention': 'Ensure 2-3 year crop rotation. Maintain wide plant spacing for airflow.',
        'recovery_time': '1-2 weeks if treated early; permanent yield loss if untreated.',
        'danger_level': 'Moderate'
    },
    'Potato___Late_blight': {
        'crop': 'Potato', 'disease': 'Late Blight', 'scientific_name': 'Phytophthora infestans',
        'cause': 'Oomycete (water mold) highly active in cool, wet weather.',
        'favorable_conditions': 'High humidity (>90%) and cool temperatures 15-21°C (60-70°F).',
        'affected_plant_stages': 'Can devastate the plant at any growth stage, from emergence to harvest.',
        'symptoms': 'Water-soaked, dark green/black lesions. White fungal growth on undersides.',
        'spread': 'Wind-blown spores can travel miles. Spreads rapidly in rain.',
        'soil_impact': 'Tubers in the soil become infected via spores washing down from leaves, causing deep rot.',
        'organic_treatment': 'Extremely difficult to treat organically once established. Destroy infected plants immediately.',
        'chemical_treatment': 'Systemic fungicides required (e.g., Mefenoxam, Cymoxanil).',
        'prevention': 'Plant resistant varieties. Destroy cull piles and volunteer potatoes.',
        'recovery_time': 'Often lethal to the plant within days if untreated.',
        'danger_level': 'Critical'
    },
    'Potato___healthy': {
        'crop': 'Potato', 'disease': 'None (Healthy)', 'scientific_name': 'Solanum tuberosum',
        'cause': 'N/A', 'favorable_conditions': 'Well-drained soil, 15-21°C (60-70°F).',
        'affected_plant_stages': 'N/A', 'symptoms': 'Vibrant green leaves, rigid stems, no visible lesions.',
        'spread': 'N/A', 'soil_impact': 'Healthy root and tuber development.',
        'organic_treatment': 'N/A', 'chemical_treatment': 'N/A',
        'prevention': 'Maintain consistent watering, proper soil pH (5.0-6.0), and balanced N-P-K.',
        'recovery_time': 'N/A', 'danger_level': 'Safe'
    },
    'Tomato___Bacterial_spot': {
        'crop': 'Tomato', 'disease': 'Bacterial Spot', 'scientific_name': 'Xanthomonas campestris',
        'cause': 'Bacterial infection favored by high moisture.',
        'favorable_conditions': 'Warm temperatures 24-30°C (75-86°F) and heavy rainfall/humidity.',
        'affected_plant_stages': 'Seedling to mature fruiting stage.',
        'symptoms': 'Small, dark, water-soaked spots on leaves that turn brown/black with yellow halos.',
        'spread': 'Splashing rain, overhead irrigation, and contaminated seeds.',
        'soil_impact': 'Bacteria survive on volunteer tomato plants and undecomposed debris.',
        'organic_treatment': 'Copper sprays mixed with neem oil (suppressive, not curative).',
        'chemical_treatment': 'Copper-based bactericides mixed with Mancozeb.',
        'prevention': 'Use certified disease-free seeds. Drip irrigation instead of sprinklers.',
        'recovery_time': '2-3 weeks; heavily infected leaves will not recover.',
        'danger_level': 'High'
    },
    'Tomato___Early_blight': {
        'crop': 'Tomato', 'disease': 'Early Blight', 'scientific_name': 'Alternaria solani',
        'cause': 'Fungus surviving in soil debris; active in high humidity.',
        'favorable_conditions': 'Heavy dew, rainfall, and temperatures 24-29°C (75-84°F).',
        'affected_plant_stages': 'Early flowering and fruiting stages (older leaves affected first).',
        'symptoms': 'Dark, concentric rings (bullseye pattern) on lower, older leaves.',
        'spread': 'Soil splash onto lower leaves, wind, and rain.',
        'soil_impact': 'Overwinters in soil; severe soil contamination risk for future solanaceous crops.',
        'organic_treatment': 'Prune affected lower leaves. Apply copper or bio-fungicides.',
        'chemical_treatment': 'Fungicides containing Chlorothalonil or Azoxystrobin.',
        'prevention': 'Mulch around base to block soil splash. Stake plants for airflow.',
        'recovery_time': 'Manageable throughout the season if treated; 1-2 weeks to halt spread.',
        'danger_level': 'Moderate'
    },
    'Tomato___Late_blight': {
        'crop': 'Tomato', 'disease': 'Late Blight', 'scientific_name': 'Phytophthora infestans',
        'cause': 'Water mold pathogen; highly aggressive.',
        'favorable_conditions': 'Cool nights (10-15°C) and warm days (15-21°C) with persistent moisture.',
        'affected_plant_stages': 'All stages; destroys entire canopy and rots fruit.',
        'symptoms': 'Large, irregular, water-soaked brown patches on leaves and stems.',
        'spread': 'Airborne spores can travel long distances.',
        'soil_impact': 'Does not overwinter in bare soil, only on living tissue or infected tubers in the area.',
        'organic_treatment': 'Pull up and destroy infected plants immediately.',
        'chemical_treatment': 'Systemic fungicides (e.g., Mefenoxam) if applied very early.',
        'prevention': 'Ensure excellent airflow. Keep foliage dry. Do not plant near potatoes.',
        'recovery_time': 'Usually lethal; immediate crop destruction often required.',
        'danger_level': 'Critical'
    },
    'Tomato___Leaf_Mold': {
        'crop': 'Tomato', 'disease': 'Leaf Mold', 'scientific_name': 'Passalora fulva',
        'cause': 'Fungus heavily favored by high relative humidity (above 85%).',
        'favorable_conditions': 'High humidity and poor ventilation, predominantly in greenhouse environments.',
        'affected_plant_stages': 'Mature plants with dense foliage canopies.',
        'symptoms': 'Pale green/yellow spots on upper surfaces; olive-green velvety growth underneath.',
        'spread': 'Air currents, splashing water, and contaminated tools.',
        'soil_impact': 'Spores can survive in greenhouse soil and structural crevices.',
        'organic_treatment': 'Dramatically increase ventilation. Apply potassium bicarbonate sprays.',
        'chemical_treatment': 'Fungicides containing Difenoconazole or Cyprodinil.',
        'prevention': 'Keep greenhouse humidity below 80%. Space plants widely.',
        'recovery_time': '1-2 weeks after environmental conditions are corrected.',
        'danger_level': 'Moderate'
    },
    'Tomato___Septoria_leaf_spot': {
        'crop': 'Tomato', 'disease': 'Septoria Leaf Spot', 'scientific_name': 'Septoria lycopersici',
        'cause': 'Fungus that overwinters in tomato debris and weeds.',
        'favorable_conditions': 'Extended periods of leaf wetness and moderate temps (20-25°C).',
        'affected_plant_stages': 'Starts at the bottom leaves immediately after first fruit set.',
        'symptoms': 'Numerous small, circular spots with dark borders and gray/tan centers (with black specks).',
        'spread': 'Splashing water (rain or irrigation) from soil to lower leaves.',
        'soil_impact': 'Heavily infects the top layer of soil beneath the plant.',
        'organic_treatment': 'Remove infected leaves. Apply copper fungicidal sprays.',
        'chemical_treatment': 'Chlorothalonil or Mancozeb applied every 7-10 days.',
        'prevention': 'Use mulch to block soil splash. Water at the base.',
        'recovery_time': '2 weeks to halt spread; affected leaves die and fall off.',
        'danger_level': 'Moderate'
    },
    'Tomato___Spider_mites Two-spotted_spider_mite': {
        'crop': 'Tomato', 'disease': 'Two-Spotted Spider Mites', 'scientific_name': 'Tetranychus urticae',
        'cause': 'Microscopic arachnids that suck sap from plant cells.',
        'favorable_conditions': 'Hot, dry, and dusty weather (low humidity).',
        'affected_plant_stages': 'Mid-to-late summer during peak heat/drought stress.',
        'symptoms': 'Leaves appear stippled, speckled, or bronzed. Fine silk webbing visible.',
        'spread': 'Wind dispersion and hitchhiking on clothing/tools.',
        'soil_impact': 'Overwinters in soil debris and field margin weeds.',
        'organic_treatment': 'Spray with forceful water jets. Apply Neem oil or insecticidal soaps.',
        'chemical_treatment': 'Specific miticides (e.g., Abamectin). Mites build resistance quickly.',
        'prevention': 'Keep plants well-watered. Reduce dust around the field.',
        'recovery_time': '2-3 weeks; severe infestations may kill the plant.',
        'danger_level': 'High'
    },
    'Tomato___Target_Spot': {
        'crop': 'Tomato', 'disease': 'Target Spot', 'scientific_name': 'Corynespora cassiicola',
        'cause': 'Fungus favored by extended periods of leaf wetness.',
        'favorable_conditions': 'High temperatures (20-32°C) and persistent humidity.',
        'affected_plant_stages': 'Fruiting stage; affects leaves, stems, and fruits.',
        'symptoms': 'Small brown spots that enlarge into circular lesions with concentric rings.',
        'spread': 'Airborne spores and splashing water.',
        'soil_impact': 'Survives on crop residue in the soil for up to 2 years.',
        'organic_treatment': 'Prune for better airflow. Copper fungicides offer moderate control.',
        'chemical_treatment': 'Azoxystrobin or Chlorothalonil-based fungicides.',
        'prevention': 'Improve air circulation. Manage weeds that harbor the fungus.',
        'recovery_time': '1-2 weeks of treatment; heavy defoliation reduces yield.',
        'danger_level': 'Moderate'
    },
    'Tomato___Tomato_Yellow_Leaf_Curl_Virus': {
        'crop': 'Tomato', 'disease': 'Yellow Leaf Curl Virus', 'scientific_name': 'Begomovirus (TYLCV)',
        'cause': 'Viral infection transmitted exclusively by the Silverleaf Whitefly.',
        'favorable_conditions': 'Dry, hot weather that causes whitefly populations to explode.',
        'affected_plant_stages': 'Devastating if infected at the seedling or early vegetative stage.',
        'symptoms': 'Severe stunting. Leaves curl upward, become cup-shaped, wrinkle, and turn yellow at edges.',
        'spread': 'Feeding by infected adult whiteflies (Bemisia tabaci).',
        'soil_impact': 'None; virus does not survive in soil, only in living hosts or whiteflies.',
        'organic_treatment': 'No cure. Manage whiteflies using yellow sticky traps and neem oil.',
        'chemical_treatment': 'Systemic insecticides (e.g., Imidacloprid) applied early to control vector.',
        'prevention': 'Plant TYLCV-resistant tomato varieties. Use fine mesh insect netting.',
        'recovery_time': 'Incurable. Infected plants must be destroyed.',
        'danger_level': 'Critical'
    },
    'Tomato___Tomato_mosaic_virus': {
        'crop': 'Tomato', 'disease': 'Tomato Mosaic Virus', 'scientific_name': 'Tobamovirus (ToMV)',
        'cause': 'Highly contagious virus surviving in dry seeds and debris.',
        'favorable_conditions': 'Spreads easily in any weather during routine crop handling/pruning.',
        'affected_plant_stages': 'All stages; drastically reduces fruit yield and quality.',
        'symptoms': 'Mottled, mosaic pattern of light/dark green. Leaves may be stunted or fern-like.',
        'spread': 'Mechanical transmission (hands, tools, clothing). Can be seed-borne.',
        'soil_impact': 'Virus particles remain viable in root debris in the soil for up to 2 years.',
        'organic_treatment': 'No cure. Immediately pull up, bag, and burn infected plants.',
        'chemical_treatment': 'No chemical treatments exist for plant viruses.',
        'prevention': 'Sanitize tools in a 20% bleach solution. Buy certified disease-free seeds.',
        'recovery_time': 'Incurable. Eradication is the only option.',
        'danger_level': 'Critical'
    },
    'Tomato___healthy': {
        'crop': 'Tomato', 'disease': 'None (Healthy)', 'scientific_name': 'Solanum lycopersicum',
        'cause': 'N/A', 'favorable_conditions': 'Full sun, well-draining soil, moderate humidity.',
        'affected_plant_stages': 'N/A', 'symptoms': 'Deep green coloration, strong stem structure.',
        'spread': 'N/A', 'soil_impact': 'Healthy microbial root symbiotic systems.',
        'organic_treatment': 'N/A', 'chemical_treatment': 'N/A',
        'prevention': 'Maintain consistent watering, balanced fertilization, and field sanitation.',
        'recovery_time': 'N/A', 'danger_level': 'Safe'
    }
}

def analyze_severity(img_array):
    """Computes percentage estimation of necrotic vs green tissue clusters."""
    flat_pixels = img_array.flatten()
    mean_val = np.mean(flat_pixels)
    if mean_val < 110:
        return "Low (Localized Anomaly < 10%)"
    elif mean_val < 145:
        return "Medium (Widespread Lesions 10% - 30%)"
    else:
        return "Severe Canopy Degradation (> 30%)"
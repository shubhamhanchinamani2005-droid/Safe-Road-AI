const express = require('express');
const mongoose = require('mongoose');
const cors = require('cors');
const dotenv = require('dotenv');

dotenv.config();

const app = express();
app.use(cors({ origin: "*" }));
app.use(express.json({ limit: '50mb' }));
app.use(express.urlencoded({ limit: '50mb', extended: true }));

const AI_ENGINE_URL = process.env.AI_ENGINE_URL || "http://127.0.0.1:8000";

const MONGO_URI = process.env.MONGO_URI || 'mongodb://127.0.0.1:27017/saferoad';
let useInMemory = false;
const inMemoryReports = [];

function connectMongo() {
    mongoose.connect(MONGO_URI).then(() => {
        console.log("Connected to MongoDB.");
        useInMemory = false;
    }).catch(err => {
        console.warn("MongoDB connection failed, falling back to In-Memory storage. Error:", err.message);
        useInMemory = true;
        setTimeout(connectMongo, 15000);
    });
}
connectMongo();

const Report = require('./models/Report');

function getDistanceFromLatLonInKm(lat1, lon1, lat2, lon2) {
  const R = 6371; 
  const dLat = (lat2 - lat1) * (Math.PI / 180);
  const dLon = (lon2 - lon1) * (Math.PI / 180);
  const a = Math.sin(dLat / 2) * Math.sin(dLat / 2) +
    Math.cos(lat1 * (Math.PI / 180)) * Math.cos(lat2 * (Math.PI / 180)) *
    Math.sin(dLon / 2) * Math.sin(dLon / 2);
  const c = 2 * Math.atan2(Math.sqrt(a), Math.sqrt(1 - a));
  return R * c;
}

app.get('/health', async (req, res) => {
    let aiEngineAwake = false;
    try {
        const aiPing = await fetch(`${AI_ENGINE_URL}/health`, { signal: AbortSignal.timeout(4000) });
        aiEngineAwake = aiPing.ok;
    } catch (_) {
        aiEngineAwake = false;
    }
    res.status(200).json({
        status: 'ok',
        service: 'backend',
        mongo_connected: !useInMemory,
        ai_engine_awake: aiEngineAwake
    });
});

app.post('/api/reports', async (req, res) => {
    try {
        const { lat, lng, deviceLat, deviceLng, image_url, damage_type, severity, ai_verification } = req.body;
        
        if (!image_url) {
            return res.status(400).json({ 
                success: false, 
                error: "MISSING_IMAGE", 
                message: "A photo of the road hazard is required." 
            });
        }

        // --- STRICT 500m PROXIMITY CHECK ---
        if (typeof lat !== 'number' || typeof lng !== 'number' || typeof deviceLat !== 'number' || typeof deviceLng !== 'number') {
            return res.status(400).json({
                success: false,
                error: "LOCATION_REQUIRED",
                message: "Both photo GPS coordinates and live device GPS coordinates are required."
            });
        }
        const proximityKm = getDistanceFromLatLonInKm(deviceLat, deviceLng, lat, lng);
        if (proximityKm > 0.5) {
            return res.status(403).json({
                success: false,
                error: "PROXIMITY_CHECK_FAILED",
                message: `You are ${(proximityKm * 1000).toFixed(0)}m away from the hazard. Reports are only accepted within a 500m radius.`
            });
        }

        // --- STRICT AI ROAD DAMAGE VALIDATION ---
        // Fast-path: If client already performed AI verification and passed it, use it directly
        let aiValData = (ai_verification && ai_verification.is_road_damage) ? ai_verification : null;
        let aiEngineReachable = Boolean(aiValData);

        if (!aiValData) {
            try {
                const valResponse = await fetch(`${AI_ENGINE_URL}/validate-road-damage`, {
                    method: 'POST',
                    headers: { 'Content-Type': 'application/json' },
                    body: JSON.stringify({ image: image_url }),
                    signal: AbortSignal.timeout(10000)
                });
                if (valResponse.ok) {
                    aiValData = await valResponse.json();
                    aiEngineReachable = true;
                }
            } catch (valErr) {
                console.warn("AI Engine validation endpoint unreachable:", valErr.message);
            }
        }

        // If AI Engine is offline, block submission — cannot verify photo is road damage
        if (!aiEngineReachable) {
            return res.status(503).json({
                success: false,
                error: "AI_ENGINE_OFFLINE",
                message: "The AI verification engine is currently offline. Road damage photos cannot be validated. Please ensure the AI Engine is running and try again."
            });
        }

        // If AI Engine explicitly rejected the photo as non-road or undamaged, REJECT the report!
        if (aiValData && aiValData.is_road_damage === false) {
            return res.status(400).json({
                success: false,
                error: "REJECTED_NON_ROAD_IMAGE",
                message: aiValData.rejection_reason || "Uploaded photo does not show valid road damage. Please take a clear photo of road damage (pothole, cracks, or hazard)."
            });
        }

        // Citizen's Visual Severity determines the base danger zone
        const userSeverity = severity || 'Medium';
        const resolvedDamageType = damage_type || (aiValData && aiValData.is_road_damage && aiValData.damage_type !== 'None' ? aiValData.damage_type : 'Pothole');
        const duplicateThreshold = 0.02; // 20m for duplicates

        // Count existing pending reports of the same damage_type within 20m for cluster risk escalation
        let nearbyDuplicateCount = 0;
        let existingReports = [];
        if (useInMemory) {
            inMemoryReports.forEach(oldReport => {
                const [oldLng, oldLat] = oldReport.location.coordinates;
                const dist = getDistanceFromLatLonInKm(lat, lng, oldLat, oldLng);
                if (dist <= duplicateThreshold && oldReport.damage_type === resolvedDamageType && oldReport.status === 'Pending') {
                    nearbyDuplicateCount += 1;
                }
            });
        } else {
            existingReports = await Report.find(
                { status: { $nin: ['Outdated', 'Repaired'] } },
                { location: 1, damage_type: 1, status: 1 }
            ).lean();
            for (const oldReport of existingReports) {
                const [oldLng, oldLat] = oldReport.location.coordinates;
                const dist = getDistanceFromLatLonInKm(lat, lng, oldLat, oldLng);
                if (dist <= duplicateThreshold && oldReport.damage_type === resolvedDamageType && oldReport.status === 'Pending') {
                    nearbyDuplicateCount += 1;
                }
            }
        }

        const duplicate_count = nearbyDuplicateCount + 1;

        const payload = {
            lat: lat || 0,
            lng: lng || 0,
            damage_type: resolvedDamageType,
            severity: userSeverity,
            image_metrics: aiValData ? aiValData.metrics : null,
            duplicate_count
        };

        // Base danger zone from Visual Severity, escalated when multiple citizens report the same hazard within 20m
        const escalateCategory = (baseCat, dupCount) => {
            if (dupCount >= 3) return 'Red';
            if (dupCount === 2) {
                if (baseCat === 'Green') return 'Yellow';
                if (baseCat === 'Yellow') return 'Red';
            }
            return baseCat;
        };

        const baseCategory = userSeverity === 'High' ? 'Red' : (userSeverity === 'Medium' ? 'Yellow' : 'Green');
        let risk_category = escalateCategory(baseCategory, duplicate_count);
        let risk_score = (userSeverity === 'High' ? 80 : (userSeverity === 'Medium' ? 50 : 25)) + Math.min(15, (duplicate_count - 1) * 5);
        risk_score = Math.min(risk_score, 100);

        try {
            const aiResponse = await fetch(`${AI_ENGINE_URL}/predict`, {
                method: 'POST',
                headers: { 'Content-Type': 'application/json' },
                body: JSON.stringify(payload),
                signal: AbortSignal.timeout(5000)
            });
            if (aiResponse.ok) {
                const aiData = await aiResponse.json();
                risk_score = aiData.risk_score;
                risk_category = escalateCategory(baseCategory, duplicate_count);
            }
        } catch (aiErr) {
            console.error("AI engine prediction unavailable, using fallback score:", aiErr.message);
        }

        const reportData = {
            location: {
                type: 'Point',
                coordinates: [lng, lat]
            },
            image_url: image_url || '',
            damage_type: resolvedDamageType,
            severity: userSeverity,
            risk_score,
            risk_category,
            ai_confidence: aiValData ? aiValData.confidence : 0.90,
            ai_metrics: aiValData ? aiValData.metrics : {},
            is_duplicate: nearbyDuplicateCount > 0,
            status: 'Pending',
            createdAt: new Date(),
            _id: new mongoose.Types.ObjectId().toString()
        };

        if (useInMemory) {
            inMemoryReports.push(reportData);
            if (risk_category === 'Red') {
                console.log(`[ALERT] Mock SMS sent to nearby citizens: High hazard reported at ${lat}, ${lng} (${resolvedDamageType})`);
            }
            return res.status(201).json({ success: true, report: reportData });
        }

        const report = new Report(reportData);
        await report.save();
        
        if (risk_category === 'Red') {
            console.log(`[ALERT] Mock SMS sent to nearby citizens: High hazard reported at ${lat}, ${lng} (${resolvedDamageType})`);
        }

        res.status(201).json({ success: true, report });
    } catch (error) {
        console.error("Error in POST /api/reports:", error);
        res.status(500).json({ error: error.message });
    }
});

app.get('/api/reports', async (req, res) => {
    try {
        if (useInMemory) {
            return res.status(200).json([...inMemoryReports].sort((a,b) => b.createdAt - a.createdAt));
        }
        const reports = await Report.find().sort({ createdAt: -1 });
        res.status(200).json(reports);
    } catch (error) {
        res.status(500).json({ error: error.message });
    }
});

app.delete('/api/reports/:id', async (req, res) => {
    try {
        const id = req.params.id;
        if (useInMemory) {
            const index = inMemoryReports.findIndex(r => r._id === id);
            if (index !== -1) {
                inMemoryReports.splice(index, 1);
                return res.status(200).json({ success: true, message: "Deleted from memory" });
            } else {
                return res.status(404).json({ error: "Not found" });
            }
        }

        const deleted = await Report.findByIdAndDelete(id);
        if (deleted) {
            res.status(200).json({ success: true, message: "Deleted" });
        } else {
            res.status(404).json({ error: "Not found" });
        }
    } catch (error) {
        res.status(500).json({ error: error.message });
    }
});

app.patch('/api/reports/:id/repair', async (req, res) => {
    try {
        const id = req.params.id;
        if (useInMemory) {
            const report = inMemoryReports.find(r => r._id === id);
            if (report) {
                report.status = 'Repaired';
                report.risk_category = 'Black';
                return res.status(200).json({ success: true, report });
            } else {
                return res.status(404).json({ error: "Not found" });
            }
        }

        const report = await Report.findByIdAndUpdate(
            id,
            { status: 'Repaired', risk_category: 'Black' },
            { new: true }
        );
        if (report) {
            res.status(200).json({ success: true, report });
        } else {
            res.status(404).json({ error: "Not found" });
        }
    } catch (error) {
        res.status(500).json({ error: error.message });
    }
});

app.get('/api/analytics', async (req, res) => {
    try {
        if (useInMemory) {
            return res.status(200).json({
                total: inMemoryReports.length,
                red: inMemoryReports.filter(r => r.risk_category === 'Red').length,
                yellow: inMemoryReports.filter(r => r.risk_category === 'Yellow').length,
                green: inMemoryReports.filter(r => r.risk_category === 'Green').length,
            });
        }

        const total = await Report.countDocuments();
        const red = await Report.countDocuments({ risk_category: 'Red' });
        const yellow = await Report.countDocuments({ risk_category: 'Yellow' });
        const green = await Report.countDocuments({ risk_category: 'Green' });
        res.status(200).json({ total, red, yellow, green });
    } catch (error) {
        res.status(500).json({ error: error.message });
    }
});

let municipalPassword = process.env.MUNICIPAL_PASSWORD || 'admin123';

app.post('/api/auth/login', (req, res) => {
    const { password } = req.body;
    const input = (password || '').trim();
    if (input === municipalPassword.trim()) {
        return res.status(200).json({ success: true, message: "Authenticated" });
    }
    return res.status(401).json({ success: false, error: "Incorrect password. Please try again." });
});

app.post('/api/auth/change-password', (req, res) => {
    const { currentPassword, newPassword } = req.body;
    if ((currentPassword || '').trim() !== municipalPassword.trim()) {
        return res.status(401).json({ success: false, error: "Incorrect current password." });
    }
    if (!(newPassword || '').trim()) {
        return res.status(400).json({ success: false, error: "New password cannot be empty." });
    }
    municipalPassword = newPassword.trim();
    return res.status(200).json({ success: true, message: "Password updated successfully across all devices." });
});

app.post('/api/ai/analyze', async (req, res) => {
    try {
        const aiResponse = await fetch(`${AI_ENGINE_URL}/analyze-image`, {
            method: 'POST',
            headers: { 'Content-Type': 'application/json' },
            body: JSON.stringify(req.body)
        });
        const data = await aiResponse.json();
        res.status(aiResponse.status).json(data);
    } catch (error) {
        console.error("AI analysis failed:", error);
        res.status(500).json({ error: "AI Engine unavailable" });
    }
});

const PORT = process.env.PORT || 5000;
const server = app.listen(PORT, '0.0.0.0', () => {
    console.log(`Server running on port ${PORT} (accessible on all network interfaces)`);
});

server.on('error', (err) => {
    if (err.code === 'EADDRINUSE') {
        console.error(`Port ${PORT} is already in use. Please close the other process or change the PORT.`);
        process.exit(1);
    } else {
        console.error("Server error:", err);
    }
});

// Global Error Handlers for robust operation
process.on('uncaughtException', (err) => {
    console.error('CRITICAL: Uncaught Exception:', err);
});

process.on('unhandledRejection', (reason, promise) => {
    console.error('CRITICAL: Unhandled Rejection at:', promise, 'reason:', reason);
});

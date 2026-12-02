use serde::{Deserialize, Serialize};

use crate::error::{EngineError, ErrorCode, Result};

#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(try_from = "RawTextRange")]
pub struct TextRange {
    start: usize,
    end: usize,
}

#[derive(Deserialize)]
struct RawTextRange {
    start: usize,
    end: usize,
}

impl TryFrom<RawTextRange> for TextRange {
    type Error = EngineError;

    fn try_from(raw: RawTextRange) -> Result<Self> {
        Self::new(raw.start, raw.end)
    }
}

impl TextRange {
    pub fn new(start: usize, end: usize) -> Result<Self> {
        if start > end {
            return Err(EngineError::new(
                ErrorCode::InvalidInput,
                "text range start must not exceed end",
            )
            .with_detail("start", start)
            .with_detail("end", end));
        }
        Ok(Self { start, end })
    }

    pub const fn start(self) -> usize {
        self.start
    }

    pub const fn end(self) -> usize {
        self.end
    }
}

#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct ImageData {
    pub mime_type: String,
    pub base64: String,
}

impl ImageData {
    pub fn validate(&self) -> Result<()> {
        if self.mime_type.trim().is_empty() {
            return Err(EngineError::new(
                ErrorCode::InvalidInput,
                "image mime_type must not be empty",
            ));
        }
        if self.base64.trim().is_empty() {
            return Err(EngineError::new(
                ErrorCode::InvalidInput,
                "image base64 payload must not be empty",
            ));
        }
        Ok(())
    }
}

#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(tag = "status", rename_all = "snake_case")]
pub enum ImageAvailability {
    Available(ImageData),
    Unavailable { reason: String },
}

impl ImageAvailability {
    pub fn is_available(&self) -> bool {
        matches!(self, Self::Available(_))
    }
}

#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct FileAttachment {
    pub filename: String,
    pub mime_type: String,
    pub base64: String,
}

impl FileAttachment {
    pub fn validate(&self) -> Result<()> {
        if self.filename.trim().is_empty() {
            return Err(EngineError::new(
                ErrorCode::InvalidInput,
                "file attachment filename must not be empty",
            ));
        }
        if self.mime_type.trim().is_empty() {
            return Err(EngineError::new(
                ErrorCode::InvalidInput,
                "file attachment mime_type must not be empty",
            ));
        }
        if self.base64.trim().is_empty() {
            return Err(EngineError::new(
                ErrorCode::InvalidInput,
                "file attachment base64 payload must not be empty",
            ));
        }
        Ok(())
    }
}

#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(tag = "type", rename_all = "snake_case")]
pub enum ContentPart {
    Text {
        text: String,
    },
    Image {
        #[serde(default, skip_serializing_if = "Option::is_none")]
        label_range: Option<TextRange>,
        image: ImageAvailability,
    },
    File(FileAttachment),
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn text_range_rejects_inverted_bounds() {
        let empty = TextRange::new(0, 0).unwrap();
        assert_eq!((empty.start(), empty.end()), (0, 0));
        let ordered = TextRange::new(2, 5).unwrap();
        assert_eq!((ordered.start(), ordered.end()), (2, 5));
        assert_eq!(
            TextRange::new(6, 5).unwrap_err().code,
            ErrorCode::InvalidInput
        );
    }

    #[test]
    fn text_range_enforces_ordering_during_deserialization() {
        let empty: TextRange = serde_json::from_str(r#"{"start":4,"end":4}"#).unwrap();
        assert_eq!(empty, TextRange::new(4, 4).unwrap());

        let ordered: TextRange = serde_json::from_str(r#"{"start":2,"end":9}"#).unwrap();
        assert_eq!(ordered, TextRange::new(2, 9).unwrap());

        assert!(serde_json::from_str::<TextRange>(r#"{"start":6,"end":5}"#).is_err());

        let invalid_image_part = r#"{
            "type": "image",
            "label_range": {"start": 6, "end": 5},
            "image": {"status": "available", "mime_type": "image/png", "base64": "AQID"}
        }"#;
        assert!(serde_json::from_str::<ContentPart>(invalid_image_part).is_err());
    }

    #[test]
    fn unavailable_image_preserves_reason_through_round_trip() {
        let part = ContentPart::Image {
            label_range: Some(TextRange::new(0, 10).unwrap()),
            image: ImageAvailability::Unavailable {
                reason: "corrupted base64 payload".into(),
            },
        };
        let encoded = serde_json::to_string(&part).unwrap();
        let decoded: ContentPart = serde_json::from_str(&encoded).unwrap();
        assert_eq!(decoded, part);
        let ContentPart::Image { image, .. } = decoded else {
            panic!("expected image part");
        };
        assert!(!image.is_available());
    }

    #[test]
    fn attachment_validators_reject_blank_required_fields() {
        let blank_mime = ImageData {
            mime_type: "  ".into(),
            base64: "AQID".into(),
        };
        assert_eq!(
            blank_mime.validate().unwrap_err().code,
            ErrorCode::InvalidInput
        );

        let blank_data = ImageData {
            mime_type: "image/png".into(),
            base64: "".into(),
        };
        assert_eq!(
            blank_data.validate().unwrap_err().code,
            ErrorCode::InvalidInput
        );

        let blank_file = FileAttachment {
            filename: "".into(),
            mime_type: "application/pdf".into(),
            base64: "AQID".into(),
        };
        assert_eq!(
            blank_file.validate().unwrap_err().code,
            ErrorCode::InvalidInput
        );
    }
}

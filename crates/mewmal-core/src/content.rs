use serde::{Deserialize, Serialize};

use crate::error::{EngineError, ErrorCode, Result};

#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct TextRange {
    pub start: usize,
    pub end: usize,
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
        assert!(TextRange::new(0, 0).is_ok());
        assert!(TextRange::new(2, 5).is_ok());
        assert_eq!(
            TextRange::new(6, 5).unwrap_err().code,
            ErrorCode::InvalidInput
        );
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
